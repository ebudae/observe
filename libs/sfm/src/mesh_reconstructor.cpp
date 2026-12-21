#include "observe/sfm/mesh_reconstructor.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

namespace observe::sfm {

namespace {

using namespace observe::core;

bool is_cancelled(const std::atomic<bool>* flag) noexcept {
    return flag != nullptr && flag->load(std::memory_order_relaxed);
}

void report_prog(const SfmProgressCallback& cb, float frac, std::string stage, std::string detail = {}) {
    if (!cb) return;
    cb(SfmProgress{std::clamp(frac, 0.0f, 1.0f), std::move(stage), std::move(detail)});
}

struct WorkingPoint {
    glm::vec3 pos{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    glm::vec3 color{0.8f, 0.8f, 0.8f};
    float weight = 1.0f;
    bool has_normal = false;
    bool is_ground = false;
};

struct TsdfVoxel {
    float tsdf_w = 0.0f;
    float weight = 0.0f;
    float r_w = 0.0f;
    float g_w = 0.0f;
    float b_w = 0.0f;
    float ground_w = 0.0f;
};

struct CellKeyHash {
    std::size_t operator()(const std::uint64_t k) const noexcept {
        std::uint64_t x = k;
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return static_cast<std::size_t>(x);
    }
};

std::uint64_t pack_grid_key(int x, int y, int z) noexcept {
    const std::uint64_t ux = static_cast<std::uint64_t>(x + 524288) & 0xFFFFFULL;
    const std::uint64_t uy = static_cast<std::uint64_t>(y + 524288) & 0xFFFFFULL;
    const std::uint64_t uz = static_cast<std::uint64_t>(z + 524288) & 0xFFFFFULL;
    return (ux << 40) | (uy << 20) | uz;
}

// Smallest eigenvector of a symmetric 3x3 covariance matrix via cyclic Jacobi rotations.
glm::vec3 smallest_eigenvector_sym3(const double cov[6]) noexcept {
    // cov stores [c00, c01, c02, c11, c12, c22]
    double A[3][3] = {
        {cov[0], cov[1], cov[2]},
        {cov[1], cov[3], cov[4]},
        {cov[2], cov[4], cov[5]}
    };
    double V[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0}
    };

    for (int iter = 0; iter < 16; ++iter) {
        int p = 0, q = 1;
        double max_off = std::abs(A[0][1]);
        if (std::abs(A[0][2]) > max_off) { max_off = std::abs(A[0][2]); p = 0; q = 2; }
        if (std::abs(A[1][2]) > max_off) { max_off = std::abs(A[1][2]); p = 1; q = 2; }
        if (max_off < 1e-12) break;

        const double app = A[p][p];
        const double aqq = A[q][q];
        const double apq = A[p][q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                      : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = A[q][p] = 0.0;
        for (int r = 0; r < 3; ++r) {
            if (r != p && r != q) {
                const double arp = A[r][p];
                const double arq = A[r][q];
                A[r][p] = A[p][r] = c * arp - s * arq;
                A[r][q] = A[q][r] = s * arp + c * arq;
            }
            const double vrp = V[r][p];
            const double vrq = V[r][q];
            V[r][p] = c * vrp - s * vrq;
            V[r][q] = s * vrp + c * vrq;
        }
    }

    int min_col = 0;
    if (A[1][1] < A[min_col][min_col]) min_col = 1;
    if (A[2][2] < A[min_col][min_col]) min_col = 2;
    glm::vec3 n(static_cast<float>(V[0][min_col]),
                static_cast<float>(V[1][min_col]),
                static_cast<float>(V[2][min_col]));
    const float len = glm::length(n);
    return (len > 1e-6f) ? (n / len) : glm::vec3(0.0f, 1.0f, 0.0f);
}

void estimate_missing_point_normals(std::vector<WorkingPoint>& pts,
                                    const std::vector<glm::vec3>& cams,
                                    float search_radius) {
    bool any_missing = false;
    for (const auto& p : pts) {
        if (!p.has_normal) {
            any_missing = true;
            break;
        }
    }
    if (!any_missing) return;

    const float cell = std::max(search_radius, 1e-3f);
    const float inv_cell = 1.0f / cell;
    std::unordered_map<std::uint64_t, std::vector<std::size_t>, CellKeyHash> grid;
    grid.reserve(pts.size());
    for (std::size_t i = 0; i < pts.size(); ++i) {
        const int gx = static_cast<int>(std::floor(pts[i].pos.x * inv_cell));
        const int gy = static_cast<int>(std::floor(pts[i].pos.y * inv_cell));
        const int gz = static_cast<int>(std::floor(pts[i].pos.z * inv_cell));
        grid[pack_grid_key(gx, gy, gz)].push_back(i);
    }

    glm::vec3 centroid(0.0f);
    for (const auto& p : pts) centroid += p.pos;
    if (!pts.empty()) centroid /= static_cast<float>(pts.size());

    const float r2_max = cell * cell * 2.25f;

    for (std::size_t i = 0; i < pts.size(); ++i) {
        auto& p = pts[i];
        if (p.has_normal) continue;

        const int gx = static_cast<int>(std::floor(p.pos.x * inv_cell));
        const int gy = static_cast<int>(std::floor(p.pos.y * inv_cell));
        const int gz = static_cast<int>(std::floor(p.pos.z * inv_cell));

        glm::dvec3 mean(0.0);
        std::vector<glm::dvec3> nbrs;
        nbrs.reserve(24);
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    auto it = grid.find(pack_grid_key(gx + dx, gy + dy, gz + dz));
                    if (it == grid.end()) continue;
                    for (std::size_t j : it->second) {
                        const glm::vec3 d = pts[j].pos - p.pos;
                        if (glm::dot(d, d) <= r2_max) {
                            const glm::dvec3 q(pts[j].pos);
                            nbrs.push_back(q);
                            mean += q;
                            if (nbrs.size() >= 32) break;
                        }
                    }
                    if (nbrs.size() >= 32) break;
                }
                if (nbrs.size() >= 32) break;
            }
            if (nbrs.size() >= 32) break;
        }

        glm::vec3 view_dir(0.0f, 1.0f, 0.0f);
        if (!cams.empty()) {
            float best_d2 = 1e30f;
            glm::vec3 best_cam = cams[0];
            for (const auto& c : cams) {
                const glm::vec3 dv = c - p.pos;
                const float d2 = glm::dot(dv, dv);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_cam = c;
                }
            }
            const glm::vec3 dv = best_cam - p.pos;
            const float l = glm::length(dv);
            if (l > 1e-6f) view_dir = dv / l;
        } else {
            const glm::vec3 dv = p.pos - centroid;
            const float l = glm::length(dv);
            if (l > 1e-6f) view_dir = dv / l;
        }

        if (nbrs.size() >= 5) {
            mean /= static_cast<double>(nbrs.size());
            double cov[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (const auto& q : nbrs) {
                const glm::dvec3 d = q - mean;
                cov[0] += d.x * d.x;
                cov[1] += d.x * d.y;
                cov[2] += d.x * d.z;
                cov[3] += d.y * d.y;
                cov[4] += d.y * d.z;
                cov[5] += d.z * d.z;
            }
            glm::vec3 n = smallest_eigenvector_sym3(cov);
            if (glm::dot(n, view_dir) < 0.0f) n = -n;
            p.normal = n;
        } else {
            p.normal = view_dir;
        }
        p.has_normal = true;
    }
}

void recompute_vertex_normals(MeshPreview& mesh) {
    mesh.normals.assign(mesh.vertices.size(), glm::vec3(0.0f));
    for (std::size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
        const std::uint32_t i0 = mesh.indices[i + 0];
        const std::uint32_t i1 = mesh.indices[i + 1];
        const std::uint32_t i2 = mesh.indices[i + 2];
        if (i0 >= mesh.vertices.size() || i1 >= mesh.vertices.size() || i2 >= mesh.vertices.size()) continue;
        const glm::vec3 fn = glm::cross(mesh.vertices[i1] - mesh.vertices[i0],
                                        mesh.vertices[i2] - mesh.vertices[i0]);
        mesh.normals[i0] += fn;
        mesh.normals[i1] += fn;
        mesh.normals[i2] += fn;
    }
    for (auto& n : mesh.normals) {
        const float len = glm::length(n);
        n = (len > 1e-8f) ? (n / len) : glm::vec3(0.0f, 1.0f, 0.0f);
    }
}

void smooth_mesh_edge_preserving_taubin(MeshPreview& mesh,
                                        const std::vector<float>& vertex_ground_ratio,
                                        int iterations,
                                        bool flatten_ground) {
    const std::size_t nv = mesh.vertices.size();
    if (nv < 4 || mesh.indices.empty()) {
        recompute_vertex_normals(mesh);
        return;
    }

    // Build deduplicated 1-ring vertex adjacency
    std::vector<std::vector<std::uint32_t>> adj(nv);
    for (std::size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
        const std::uint32_t a = mesh.indices[i + 0];
        const std::uint32_t b = mesh.indices[i + 1];
        const std::uint32_t c = mesh.indices[i + 2];
        if (a >= nv || b >= nv || c >= nv) continue;
        adj[a].push_back(b); adj[a].push_back(c);
        adj[b].push_back(a); adj[b].push_back(c);
        adj[c].push_back(a); adj[c].push_back(b);
    }
    for (auto& nb : adj) {
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }

    recompute_vertex_normals(mesh);

    // Non-shrinking bilateral Taubin smoothing (removes photogrammetry bumpiness while keeping sharp corners)
    const int iters = std::clamp(iterations, 0, 20);
    const float lambda = 0.48f;
    const float mu = -0.51f;
    std::vector<glm::vec3> next_pos(nv);

    auto taubin_step = [&](float factor) {
        for (std::size_t i = 0; i < nv; ++i) {
            const auto& nb = adj[i];
            if (nb.empty()) {
                next_pos[i] = mesh.vertices[i];
                continue;
            }
            const glm::vec3 ni = mesh.normals[i];
            glm::vec3 avg(0.0f);
            float wsum = 0.0f;
            for (std::uint32_t j : nb) {
                const float nd = std::max(0.0f, glm::dot(ni, mesh.normals[j]));
                // Sharp normal discontinuity -> very small smoothing weight (preserves edges!)
                const float w = 0.08f + 0.92f * nd * nd;
                avg += mesh.vertices[j] * w;
                wsum += w;
            }
            if (wsum > 1e-6f) {
                avg /= wsum;
                next_pos[i] = mesh.vertices[i] + factor * (avg - mesh.vertices[i]);
            } else {
                next_pos[i] = mesh.vertices[i];
            }
        }
        mesh.vertices.swap(next_pos);
    };

    for (int it = 0; it < iters; ++it) {
        taubin_step(lambda);
        taubin_step(mu);
        if ((it & 1) == 1) {
            recompute_vertex_normals(mesh);
        }
    }

    recompute_vertex_normals(mesh);

    // Gentle planar de-roughening on Ground / nearly horizontal flat faces
    if (flatten_ground && vertex_ground_ratio.size() == nv) {
        for (int pass = 0; pass < 3; ++pass) {
            next_pos = mesh.vertices;
            for (std::size_t i = 0; i < nv; ++i) {
                const bool flat_horiz = (std::abs(mesh.normals[i].y) > 0.94f);
                const bool is_gnd = (vertex_ground_ratio[i] > 0.35f) && (std::abs(mesh.normals[i].y) > 0.80f);
                if (!flat_horiz && !is_gnd) continue;
                const auto& nb = adj[i];
                if (nb.size() < 3) continue;

                float y_sum = 0.0f;
                float y_w = 0.0f;
                for (std::uint32_t j : nb) {
                    if (std::abs(mesh.normals[j].y) > 0.85f) {
                        y_sum += mesh.vertices[j].y;
                        y_w += 1.0f;
                    }
                }
                if (y_w >= 2.0f) {
                    const float target_y = y_sum / y_w;
                    const float blend = is_gnd ? 0.55f : 0.30f;
                    next_pos[i].y = mesh.vertices[i].y * (1.0f - blend) + target_y * blend;
                }
            }
            mesh.vertices.swap(next_pos);
        }
        recompute_vertex_normals(mesh);
    }
}

std::uint8_t float_to_u8(float v) noexcept {
    return static_cast<std::uint8_t>(std::clamp(std::lround(v * 255.0f), 0L, 255L));
}

} // namespace

MeshReconstructResult MeshReconstructor::reconstruct_from_points(
    const std::vector<EnvironmentPoint>& points,
    const std::vector<glm::dvec3>& camera_centers,
    const MeshReconstructOptions& opts,
    const std::atomic<bool>* cancel_flag,
    const SfmProgressCallback& progress) {
    const auto t0 = std::chrono::steady_clock::now();
    MeshReconstructResult out;

    report_prog(progress, 0.03f, "Malla 3D (TSDF)", "Filtrando y validando nube de puntos...");

    std::vector<WorkingPoint> pts;
    pts.reserve(points.size());
    for (const auto& pt : points) {
        if (!std::isfinite(pt.position.x) || !std::isfinite(pt.position.y) || !std::isfinite(pt.position.z)) continue;
        WorkingPoint wp;
        wp.pos = glm::vec3(pt.position);
        wp.color = glm::clamp(pt.color, glm::vec3(0.0f), glm::vec3(1.0f));
        wp.weight = std::clamp(pt.confidence, 0.2f, 2.0f);
        wp.is_ground = (pt.semantic_class == SemanticClass::Ground);
        if (pt.has_normal && std::isfinite(pt.normal.x) && std::isfinite(pt.normal.y) && std::isfinite(pt.normal.z)) {
            const float nl = glm::length(pt.normal);
            if (nl > 1e-4f) {
                wp.normal = pt.normal / nl;
                wp.has_normal = true;
            }
        }
        pts.push_back(wp);
    }

    if (pts.size() < 16) {
        out.error = "Se necesitan al menos 16 puntos 3D válidos para reconstruir una malla.";
        return out;
    }
    out.input_points_used = pts.size();

    // Compute robust bounding box (1%..99% percentile) to ignore stray outliers
    std::vector<float> xs, ys, zs;
    xs.reserve(pts.size());
    ys.reserve(pts.size());
    zs.reserve(pts.size());
    for (const auto& p : pts) {
        xs.push_back(p.pos.x);
        ys.push_back(p.pos.y);
        zs.push_back(p.pos.z);
    }
    const std::size_t q_lo = pts.size() / 100;
    const std::size_t q_hi = std::min(pts.size() - 1, pts.size() - 1 - q_lo);
    std::nth_element(xs.begin(), xs.begin() + static_cast<std::ptrdiff_t>(q_lo), xs.end());
    const float min_x = xs[q_lo];
    std::nth_element(xs.begin(), xs.begin() + static_cast<std::ptrdiff_t>(q_hi), xs.end());
    const float max_x = xs[q_hi];

    std::nth_element(ys.begin(), ys.begin() + static_cast<std::ptrdiff_t>(q_lo), ys.end());
    const float min_y = ys[q_lo];
    std::nth_element(ys.begin(), ys.begin() + static_cast<std::ptrdiff_t>(q_hi), ys.end());
    const float max_y = ys[q_hi];

    std::nth_element(zs.begin(), zs.begin() + static_cast<std::ptrdiff_t>(q_lo), zs.end());
    const float min_z = zs[q_lo];
    std::nth_element(zs.begin(), zs.begin() + static_cast<std::ptrdiff_t>(q_hi), zs.end());
    const float max_z = zs[q_hi];

    glm::vec3 bmin(min_x, min_y, min_z);
    glm::vec3 bmax(max_x, max_y, max_z);
    const glm::vec3 raw_ext = glm::max(bmax - bmin, glm::vec3(1e-3f));
    const float max_ext = std::max({raw_ext.x, raw_ext.y, raw_ext.z});
    if (max_ext < 1e-4f) {
        out.error = "La nube de puntos tiene extensión degenerada.";
        return out;
    }

    const int target_res = std::clamp(opts.grid_resolution, 24, 176);
    float voxel_size = max_ext / static_cast<float>(target_res);
    const glm::vec3 pad = glm::max(raw_ext * 0.08f, glm::vec3(voxel_size * 4.0f));
    bmin -= pad;
    bmax += pad;

    auto compute_dims = [&](float vs, int& nx, int& ny, int& nz) {
        const glm::vec3 ext = bmax - bmin;
        nx = std::max(8, static_cast<int>(std::ceil(ext.x / vs)) + 2);
        ny = std::max(8, static_cast<int>(std::ceil(ext.y / vs)) + 2);
        nz = std::max(8, static_cast<int>(std::ceil(ext.z / vs)) + 2);
    };

    int nx = 0, ny = 0, nz = 0;
    compute_dims(voxel_size, nx, ny, nz);
    // Cap total grid memory cleanly (~95 MB max)
    while (static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz) > 4000000ULL) {
        voxel_size *= 1.12f;
        compute_dims(voxel_size, nx, ny, nz);
    }

    if (is_cancelled(cancel_flag)) {
        out.cancelled = true;
        out.summary = "Reconstrucción de malla cancelada.";
        return out;
    }

    // Estimate oriented normals if input points are sparse/unoriented
    if (opts.estimate_missing_normals) {
        report_prog(progress, 0.12f, "Malla 3D (Normales)", "Estimando normales orientadas a cámara...");
        std::vector<glm::vec3> cams_f;
        cams_f.reserve(camera_centers.size());
        for (const auto& c : camera_centers) cams_f.emplace_back(c);
        estimate_missing_point_normals(pts, cams_f, voxel_size * 3.0f);
    }

    if (is_cancelled(cancel_flag)) {
        out.cancelled = true;
        out.summary = "Reconstrucción de malla cancelada.";
        return out;
    }

    // Step 1: Splat oriented points into TSDF voxel volume
    report_prog(progress, 0.25f, "Malla 3D (TSDF)",
                "Integrando " + std::to_string(pts.size()) + " pts en rejilla " +
                std::to_string(nx) + "x" + std::to_string(ny) + "x" + std::to_string(nz) + "...");

    const std::size_t total_voxels = static_cast<std::size_t>(nx) * ny * nz;
    std::vector<TsdfVoxel> grid(total_voxels);
    auto vidx = [&](int x, int y, int z) noexcept -> std::size_t {
        return (static_cast<std::size_t>(z) * ny + static_cast<std::size_t>(y)) * nx + static_cast<std::size_t>(x);
    };

    // Slightly widen splat support when meshing a sparse SfM cloud (< 12k pts) so surfaces close nicely
    const bool sparse_input = (pts.size() < 12000);
    const float trunc_vox = std::max(1.5f, sparse_input ? std::max(opts.trunc_voxels, 3.2f) : opts.trunc_voxels);
    const float tang_vox = std::max(1.1f, sparse_input ? std::max(opts.tangential_voxels, 2.5f) : opts.tangential_voxels);
    const float trunc_m = trunc_vox * voxel_size;
    const float rad_perp = tang_vox * voxel_size;
    const float rad_perp2 = rad_perp * rad_perp;
    const float inv_2sigma2 = 0.5f / (rad_perp * rad_perp * 0.36f);
    const int reach = static_cast<int>(std::ceil(std::max(trunc_vox, tang_vox)));
    const float inv_vs = 1.0f / voxel_size;

    for (std::size_t pi = 0; pi < pts.size(); ++pi) {
        if ((pi & 4095u) == 0u && is_cancelled(cancel_flag)) {
            out.cancelled = true;
            out.summary = "Reconstrucción de malla cancelada.";
            return out;
        }
        const auto& p = pts[pi];
        const float fx = (p.pos.x - bmin.x) * inv_vs;
        const float fy = (p.pos.y - bmin.y) * inv_vs;
        const float fz = (p.pos.z - bmin.z) * inv_vs;
        const int cx = static_cast<int>(std::floor(fx));
        const int cy = static_cast<int>(std::floor(fy));
        const int cz = static_cast<int>(std::floor(fz));

        const int x0 = std::max(0, cx - reach);
        const int x1 = std::min(nx - 1, cx + reach + 1);
        const int y0 = std::max(0, cy - reach);
        const int y1 = std::min(ny - 1, cy + reach + 1);
        const int z0 = std::max(0, cz - reach);
        const int z1 = std::min(nz - 1, cz + reach + 1);

        for (int z = z0; z <= z1; ++z) {
            const float vz = bmin.z + static_cast<float>(z) * voxel_size;
            const float dz = vz - p.pos.z;
            for (int y = y0; y <= y1; ++y) {
                const float vy = bmin.y + static_cast<float>(y) * voxel_size;
                const float dy = vy - p.pos.y;
                const std::size_t row_off = (static_cast<std::size_t>(z) * ny + static_cast<std::size_t>(y)) * nx;
                for (int x = x0; x <= x1; ++x) {
                    const float vx = bmin.x + static_cast<float>(x) * voxel_size;
                    const float dx = vx - p.pos.x;

                    const float sd = dx * p.normal.x + dy * p.normal.y + dz * p.normal.z;
                    if (std::abs(sd) > trunc_m) continue;

                    const float px = dx - sd * p.normal.x;
                    const float py = dy - sd * p.normal.y;
                    const float pz = dz - sd * p.normal.z;
                    const float perp2 = px * px + py * py + pz * pz;
                    if (perp2 > rad_perp2) continue;

                    const float tsdf = std::clamp(sd / trunc_m, -1.0f, 1.0f);
                    const float w = p.weight * std::exp(-perp2 * inv_2sigma2) * (1.0f - 0.45f * std::abs(tsdf));
                    TsdfVoxel& cell = grid[row_off + static_cast<std::size_t>(x)];
                    cell.tsdf_w += w * tsdf;
                    cell.weight += w;
                    cell.r_w += w * p.color.r;
                    cell.g_w += w * p.color.g;
                    cell.b_w += w * p.color.b;
                    if (p.is_ground) cell.ground_w += w;
                }
            }
        }
    }

    if (is_cancelled(cancel_flag)) {
        out.cancelled = true;
        out.summary = "Reconstrucción de malla cancelada.";
        return out;
    }

    // Step 2: Dual Surface Nets iso-surface extraction (guaranteed manifold, zero slivers, full RGB color)
    report_prog(progress, 0.58f, "Malla 3D (Superficie)", "Extrayendo isosuperficie TSDF y colores RGB...");

    const int cx_n = nx - 1;
    const int cy_n = ny - 1;
    const int cz_n = nz - 1;
    constexpr std::uint32_t kNoVert = 0xFFFFFFFFu;
    std::vector<std::uint32_t> cell_vert(static_cast<std::size_t>(cx_n) * cy_n * cz_n, kNoVert);
    auto cidx = [&](int x, int y, int z) noexcept -> std::size_t {
        return (static_cast<std::size_t>(z) * cy_n + static_cast<std::size_t>(y)) * cx_n + static_cast<std::size_t>(x);
    };

    static constexpr int kCornerOff[8][3] = {
        {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
        {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}
    };
    static constexpr int kCubeEdges[12][2] = {
        {0, 1}, {1, 2}, {2, 3}, {3, 0},
        {4, 5}, {5, 6}, {6, 7}, {7, 4},
        {0, 4}, {1, 5}, {2, 6}, {3, 7}
    };

    const float min_corner_w = 0.02f;
    MeshPreview mesh;
    std::vector<float> vert_ground_ratio;

    for (int z = 0; z < cz_n; ++z) {
        if ((z & 7) == 0 && is_cancelled(cancel_flag)) {
            out.cancelled = true;
            out.summary = "Reconstrucción de malla cancelada.";
            return out;
        }
        for (int y = 0; y < cy_n; ++y) {
            for (int x = 0; x < cx_n; ++x) {
                float vals[8];
                glm::vec3 cols[8];
                float gnds[8];
                int neg_cnt = 0;
                bool valid = true;
                for (int c = 0; c < 8; ++c) {
                    const TsdfVoxel& v = grid[vidx(x + kCornerOff[c][0], y + kCornerOff[c][1], z + kCornerOff[c][2])];
                    if (v.weight < min_corner_w) {
                        valid = false;
                        break;
                    }
                    const float inv_w = 1.0f / v.weight;
                    vals[c] = v.tsdf_w * inv_w;
                    cols[c] = glm::vec3(v.r_w * inv_w, v.g_w * inv_w, v.b_w * inv_w);
                    gnds[c] = v.ground_w * inv_w;
                    if (vals[c] < 0.0f) ++neg_cnt;
                }
                if (!valid || neg_cnt == 0 || neg_cnt == 8) continue;

                glm::vec3 acc_pos(0.0f);
                glm::vec3 acc_col(0.0f);
                float acc_gnd = 0.0f;
                int crossings = 0;

                for (int e = 0; e < 12; ++e) {
                    const int a = kCubeEdges[e][0];
                    const int b = kCubeEdges[e][1];
                    const float va = vals[a];
                    const float vb = vals[b];
                    if ((va < 0.0f) == (vb < 0.0f)) continue;
                    const float denom = vb - va;
                    const float t = (std::abs(denom) > 1e-6f) ? std::clamp(-va / denom, 0.0f, 1.0f) : 0.5f;

                    const glm::vec3 pa(static_cast<float>(x + kCornerOff[a][0]),
                                       static_cast<float>(y + kCornerOff[a][1]),
                                       static_cast<float>(z + kCornerOff[a][2]));
                    const glm::vec3 pb(static_cast<float>(x + kCornerOff[b][0]),
                                       static_cast<float>(y + kCornerOff[b][1]),
                                       static_cast<float>(z + kCornerOff[b][2]));
                    acc_pos += pa + t * (pb - pa);
                    acc_col += cols[a] + t * (cols[b] - cols[a]);
                    acc_gnd += gnds[a] + t * (gnds[b] - gnds[a]);
                    ++crossings;
                }
                if (crossings == 0) continue;

                const float inv_c = 1.0f / static_cast<float>(crossings);
                const glm::vec3 grid_p = acc_pos * inv_c;
                const glm::vec3 world_p = bmin + grid_p * voxel_size;
                const glm::vec3 rgb = glm::clamp(acc_col * inv_c, glm::vec3(0.0f), glm::vec3(1.0f));

                const std::uint32_t vid = static_cast<std::uint32_t>(mesh.vertices.size());
                cell_vert[cidx(x, y, z)] = vid;
                mesh.vertices.push_back(world_p);
                mesh.colors.push_back(rgb);
                vert_ground_ratio.push_back(acc_gnd * inv_c);
            }
        }
    }

    if (mesh.vertices.size() < 4) {
        out.error = "No se pudo extraer superficie continua del volumen TSDF (nube demasiado dispersa).";
        return out;
    }

    auto emit_quad = [&](std::uint32_t v0, std::uint32_t v1, std::uint32_t v2, std::uint32_t v3, bool flip) {
        if (v0 == kNoVert || v1 == kNoVert || v2 == kNoVert || v3 == kNoVert) return;
        const glm::vec3 d02 = mesh.vertices[v2] - mesh.vertices[v0];
        const glm::vec3 d13 = mesh.vertices[v3] - mesh.vertices[v1];
        const bool split_02 = (glm::dot(d02, d02) <= glm::dot(d13, d13));
        if (!flip) {
            if (split_02) {
                mesh.indices.push_back(v0); mesh.indices.push_back(v1); mesh.indices.push_back(v2);
                mesh.indices.push_back(v0); mesh.indices.push_back(v2); mesh.indices.push_back(v3);
            } else {
                mesh.indices.push_back(v0); mesh.indices.push_back(v1); mesh.indices.push_back(v3);
                mesh.indices.push_back(v1); mesh.indices.push_back(v2); mesh.indices.push_back(v3);
            }
        } else {
            if (split_02) {
                mesh.indices.push_back(v0); mesh.indices.push_back(v2); mesh.indices.push_back(v1);
                mesh.indices.push_back(v0); mesh.indices.push_back(v3); mesh.indices.push_back(v2);
            } else {
                mesh.indices.push_back(v0); mesh.indices.push_back(v3); mesh.indices.push_back(v1);
                mesh.indices.push_back(v1); mesh.indices.push_back(v3); mesh.indices.push_back(v2);
            }
        }
    };

    // Emit dual quads across all sign-changing interior grid edges with verified right-handed outward CCW winding
    for (int z = 1; z < cz_n; ++z) {
        for (int y = 1; y < cy_n; ++y) {
            for (int x = 1; x < cx_n; ++x) {
                const TsdfVoxel& va = grid[vidx(x, y, z)];
                if (va.weight < min_corner_w) continue;
                const bool a_neg = (va.tsdf_w < 0.0f);

                // +X edge: (x,y,z) -> (x+1,y,z), shared by 4 cells at X=x
                if (x < cx_n) {
                    const TsdfVoxel& vb = grid[vidx(x + 1, y, z)];
                    if (vb.weight >= min_corner_w && a_neg != (vb.tsdf_w < 0.0f)) {
                        emit_quad(cell_vert[cidx(x, y - 1, z - 1)],
                                  cell_vert[cidx(x, y,     z - 1)],
                                  cell_vert[cidx(x, y,     z    )],
                                  cell_vert[cidx(x, y - 1, z    )],
                                  !a_neg);
                    }
                }
                // +Y edge: (x,y,z) -> (x,y+1,z), shared by 4 cells at Y=y
                if (y < cy_n) {
                    const TsdfVoxel& vb = grid[vidx(x, y + 1, z)];
                    if (vb.weight >= min_corner_w && a_neg != (vb.tsdf_w < 0.0f)) {
                        emit_quad(cell_vert[cidx(x - 1, y, z - 1)],
                                  cell_vert[cidx(x - 1, y, z    )],
                                  cell_vert[cidx(x,     y, z    )],
                                  cell_vert[cidx(x,     y, z - 1)],
                                  !a_neg);
                    }
                }
                // +Z edge: (x,y,z) -> (x,y,z+1), shared by 4 cells at Z=z
                if (z < cz_n) {
                    const TsdfVoxel& vb = grid[vidx(x, y, z + 1)];
                    if (vb.weight >= min_corner_w && a_neg != (vb.tsdf_w < 0.0f)) {
                        emit_quad(cell_vert[cidx(x - 1, y - 1, z)],
                                  cell_vert[cidx(x,     y - 1, z)],
                                  cell_vert[cidx(x,     y,     z)],
                                  cell_vert[cidx(x - 1, y,     z)],
                                  !a_neg);
                    }
                }
            }
        }
    }

    if (mesh.indices.size() < 3) {
        out.error = "La superficie TSDF no generó triángulos válidos.";
        return out;
    }

    if (is_cancelled(cancel_flag)) {
        out.cancelled = true;
        out.summary = "Reconstrucción de malla cancelada.";
        return out;
    }

    // Step 3: Edge-preserving Taubin smoothing + flat-face / ground de-roughening
    report_prog(progress, 0.82f, "Malla 3D (Suavizado)",
                "Aplicando suavizado Taubin preservando aristas (" + std::to_string(mesh.indices.size() / 3) + " tris)...");
    smooth_mesh_edge_preserving_taubin(mesh, vert_ground_ratio, opts.taubin_iterations, opts.flatten_ground_planes);

    out.model.id = "mesh-reconstructed";
    out.model.name = "Malla 3D Reconstruida (TSDF)";
    out.model.layer = ModelLayer::StaticMain;
    out.model.preview = std::move(mesh);
    out.vertex_count = out.model.preview.vertices.size();
    out.triangle_count = out.model.preview.indices.size() / 3;
    out.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    out.success = true;

    char sbuf[256];
    std::snprintf(sbuf, sizeof(sbuf),
                  "Malla 3D lista: %zu vértices, %zu triángulos (desde %zu pts, rejilla %dx%dx%d) en %.1fs.",
                  out.vertex_count, out.triangle_count, out.input_points_used, nx, ny, nz, out.elapsed_seconds);
    out.summary = sbuf;
    out.logs.push_back(out.summary);
    report_prog(progress, 1.0f, "Malla 3D completada", out.summary);
    return out;
}

MeshReconstructResult MeshReconstructor::reconstruct_group_mesh(
    const Project& project,
    std::string_view group_id,
    const MeshReconstructOptions& opts,
    const std::atomic<bool>* cancel_flag,
    const SfmProgressCallback& progress) {
    MeshReconstructResult out;
    out.group_id = std::string(group_id);

    const Group* grp = project.find_group(group_id);
    if (!grp) {
        out.error = "Grupo no encontrado para generar malla 3D.";
        return out;
    }
    if (grp->kind != GroupKind::Atomic) {
        out.error = "Selecciona un grupo atómico para reconstruir la malla 3D.";
        return out;
    }

    std::unordered_set<std::string> hidden_islands;
    for (const auto& isl : grp->environment.islands) {
        if (!isl.visible) hidden_islands.insert(isl.id);
    }

    std::vector<EnvironmentPoint> filtered_pts;
    filtered_pts.reserve(grp->environment.points.size());
    for (const auto& pt : grp->environment.points) {
        if (!opts.target_island_id.empty()) {
            if (pt.island_id != opts.target_island_id) continue;
        } else if (!pt.island_id.empty() && hidden_islands.count(pt.island_id)) {
            continue;
        }
        // Rule R-05: Honor semantic include_in_mesh policy
        const auto pol = project.effective_policy(grp->id, pt.semantic_class);
        if (!pol.include_in_mesh) continue;
        filtered_pts.push_back(pt);
    }

    std::vector<glm::dvec3> cam_centers;
    for (const auto& pid : grp->photo_ids) {
        const Photo* ph = project.find_photo(pid);
        if (ph && ph->computed_pose.has_value()) {
            cam_centers.push_back(ph->computed_pose->position);
        }
    }

    out = reconstruct_from_points(filtered_pts, cam_centers, opts, cancel_flag, progress);
    out.group_id = grp->id;
    out.model.id = "mesh-reconstructed-" + grp->id;
    out.model.name = "Malla 3D — " + grp->name;
    return out;
}

void apply_mesh_result_to_project(Project& project,
                                  std::string_view group_id,
                                  const MeshReconstructResult& result) {
    if (!result.success) return;
    Group* grp = project.find_group(group_id);
    if (!grp) return;

    bool replaced = false;
    for (auto& m : grp->models) {
        if (m.id == result.model.id) {
            m = result.model;
            replaced = true;
            break;
        }
    }
    if (!replaced) {
        grp->models.push_back(result.model);
    }
    project.mark_dependents_dirty(group_id);
}

bool export_point_cloud_ply(const std::vector<EnvironmentPoint>& points,
                            const std::filesystem::path& out_path,
                            std::string* error_out) {
    if (points.empty()) {
        if (error_out) *error_out = "No hay puntos 3D para exportar.";
        return false;
    }
    std::error_code ec;
    if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path(), ec);
    }
    std::ofstream ofs(out_path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (error_out) *error_out = "No se pudo abrir el archivo PLY para escritura.";
        return false;
    }

    std::string buf;
    buf.reserve(std::min<std::size_t>(points.size() * 64 + 512, 32 * 1024 * 1024));
    buf += "ply\n";
    buf += "format ascii 1.0\n";
    buf += "comment Exported by Observe Photogrammetry\n";
    buf += "element vertex " + std::to_string(points.size()) + "\n";
    buf += "property float x\n";
    buf += "property float y\n";
    buf += "property float z\n";
    buf += "property float nx\n";
    buf += "property float ny\n";
    buf += "property float nz\n";
    buf += "property uchar red\n";
    buf += "property uchar green\n";
    buf += "property uchar blue\n";
    buf += "end_header\n";

    char line[192];
    for (const auto& pt : points) {
        const glm::vec3 n = pt.has_normal ? pt.normal : glm::vec3(0.0f, 1.0f, 0.0f);
        const int len = std::snprintf(
            line, sizeof(line), "%.5f %.5f %.5f %.4f %.4f %.4f %u %u %u\n",
            static_cast<float>(pt.position.x), static_cast<float>(pt.position.y), static_cast<float>(pt.position.z),
            n.x, n.y, n.z,
            static_cast<unsigned>(float_to_u8(pt.color.r)),
            static_cast<unsigned>(float_to_u8(pt.color.g)),
            static_cast<unsigned>(float_to_u8(pt.color.b)));
        if (len > 0) buf.append(line, static_cast<std::size_t>(len));
        if (buf.size() >= 4 * 1024 * 1024) {
            ofs.write(buf.data(), static_cast<std::streamsize>(buf.size()));
            buf.clear();
        }
    }
    if (!buf.empty()) {
        ofs.write(buf.data(), static_cast<std::streamsize>(buf.size()));
    }
    ofs.flush();
    if (!ofs.good()) {
        if (error_out) *error_out = "Error de escritura al guardar el archivo PLY.";
        return false;
    }
    return true;
}

bool export_mesh_ply(const MeshPreview& mesh,
                     const std::filesystem::path& out_path,
                     std::string* error_out) {
    const std::size_t nv = mesh.vertices.size();
    const std::size_t nf = mesh.indices.size() / 3;
    if (nv == 0 || nf == 0) {
        if (error_out) *error_out = "La malla 3D está vacía.";
        return false;
    }
    std::error_code ec;
    if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path(), ec);
    }
    std::ofstream ofs(out_path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (error_out) *error_out = "No se pudo abrir el archivo PLY para escritura.";
        return false;
    }

    const bool has_normals = (mesh.normals.size() == nv);
    const bool has_colors = (mesh.colors.size() == nv);

    std::string buf;
    buf.reserve(std::min<std::size_t>((nv + nf) * 48 + 512, 32 * 1024 * 1024));
    buf += "ply\n";
    buf += "format ascii 1.0\n";
    buf += "comment Exported by Observe Photogrammetry\n";
    buf += "element vertex " + std::to_string(nv) + "\n";
    buf += "property float x\n";
    buf += "property float y\n";
    buf += "property float z\n";
    buf += "property float nx\n";
    buf += "property float ny\n";
    buf += "property float nz\n";
    buf += "property uchar red\n";
    buf += "property uchar green\n";
    buf += "property uchar blue\n";
    buf += "element face " + std::to_string(nf) + "\n";
    buf += "property list uchar int vertex_indices\n";
    buf += "end_header\n";

    char line[192];
    for (std::size_t i = 0; i < nv; ++i) {
        const glm::vec3& p = mesh.vertices[i];
        const glm::vec3 n = has_normals ? mesh.normals[i] : glm::vec3(0.0f, 1.0f, 0.0f);
        const glm::vec3 c = has_colors ? mesh.colors[i] : glm::vec3(0.78f, 0.78f, 0.78f);
        const int len = std::snprintf(
            line, sizeof(line), "%.5f %.5f %.5f %.4f %.4f %.4f %u %u %u\n",
            p.x, p.y, p.z, n.x, n.y, n.z,
            static_cast<unsigned>(float_to_u8(c.r)),
            static_cast<unsigned>(float_to_u8(c.g)),
            static_cast<unsigned>(float_to_u8(c.b)));
        if (len > 0) buf.append(line, static_cast<std::size_t>(len));
        if (buf.size() >= 4 * 1024 * 1024) {
            ofs.write(buf.data(), static_cast<std::streamsize>(buf.size()));
            buf.clear();
        }
    }
    for (std::size_t f = 0; f < nf; ++f) {
        const int len = std::snprintf(
            line, sizeof(line), "3 %u %u %u\n",
            mesh.indices[f * 3 + 0], mesh.indices[f * 3 + 1], mesh.indices[f * 3 + 2]);
        if (len > 0) buf.append(line, static_cast<std::size_t>(len));
        if (buf.size() >= 4 * 1024 * 1024) {
            ofs.write(buf.data(), static_cast<std::streamsize>(buf.size()));
            buf.clear();
        }
    }
    if (!buf.empty()) {
        ofs.write(buf.data(), static_cast<std::streamsize>(buf.size()));
    }
    ofs.flush();
    if (!ofs.good()) {
        if (error_out) *error_out = "Error de escritura al guardar la malla PLY.";
        return false;
    }
    return true;
}

bool export_mesh_obj(const MeshPreview& mesh,
                     const std::filesystem::path& out_path,
                     std::string* error_out) {
    const std::size_t nv = mesh.vertices.size();
    const std::size_t nf = mesh.indices.size() / 3;
    if (nv == 0 || nf == 0) {
        if (error_out) *error_out = "La malla 3D está vacía.";
        return false;
    }
    std::error_code ec;
    if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path(), ec);
    }
    std::ofstream ofs(out_path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (error_out) *error_out = "No se pudo abrir el archivo OBJ para escritura.";
        return false;
    }

    const bool has_normals = (mesh.normals.size() == nv);
    const bool has_colors = (mesh.colors.size() == nv);

    std::string buf;
    buf.reserve(std::min<std::size_t>((nv + nf) * 56 + 256, 32 * 1024 * 1024));
    buf += "# Exported by Observe Photogrammetry\n";
    buf += "o ObserveMesh\n";

    char line[192];
    for (std::size_t i = 0; i < nv; ++i) {
        const glm::vec3& p = mesh.vertices[i];
        int len = 0;
        if (has_colors) {
            const glm::vec3& c = mesh.colors[i];
            len = std::snprintf(line, sizeof(line), "v %.5f %.5f %.5f %.4f %.4f %.4f\n",
                                p.x, p.y, p.z, c.r, c.g, c.b);
        } else {
            len = std::snprintf(line, sizeof(line), "v %.5f %.5f %.5f\n", p.x, p.y, p.z);
        }
        if (len > 0) buf.append(line, static_cast<std::size_t>(len));
        if (buf.size() >= 4 * 1024 * 1024) {
            ofs.write(buf.data(), static_cast<std::streamsize>(buf.size()));
            buf.clear();
        }
    }
    if (has_normals) {
        for (std::size_t i = 0; i < nv; ++i) {
            const glm::vec3& n = mesh.normals[i];
            const int len = std::snprintf(line, sizeof(line), "vn %.4f %.4f %.4f\n", n.x, n.y, n.z);
            if (len > 0) buf.append(line, static_cast<std::size_t>(len));
            if (buf.size() >= 4 * 1024 * 1024) {
                ofs.write(buf.data(), static_cast<std::streamsize>(buf.size()));
                buf.clear();
            }
        }
    }
    for (std::size_t f = 0; f < nf; ++f) {
        const unsigned i0 = mesh.indices[f * 3 + 0] + 1u;
        const unsigned i1 = mesh.indices[f * 3 + 1] + 1u;
        const unsigned i2 = mesh.indices[f * 3 + 2] + 1u;
        int len = 0;
        if (has_normals) {
            len = std::snprintf(line, sizeof(line), "f %u//%u %u//%u %u//%u\n", i0, i0, i1, i1, i2, i2);
        } else {
            len = std::snprintf(line, sizeof(line), "f %u %u %u\n", i0, i1, i2);
        }
        if (len > 0) buf.append(line, static_cast<std::size_t>(len));
        if (buf.size() >= 4 * 1024 * 1024) {
            ofs.write(buf.data(), static_cast<std::streamsize>(buf.size()));
            buf.clear();
        }
    }
    if (!buf.empty()) {
        ofs.write(buf.data(), static_cast<std::streamsize>(buf.size()));
    }
    ofs.flush();
    if (!ofs.good()) {
        if (error_out) *error_out = "Error de escritura al guardar la malla OBJ.";
        return false;
    }
    return true;
}

} // namespace observe::sfm
