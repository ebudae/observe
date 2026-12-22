#include "observe/sfm/mesh_reconstructor.hpp"
#include "observe/core/path_utf8.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <numeric>
#include <queue>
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
    float local_spacing = 0.0f;
    bool has_normal = false;
    bool is_ground = false;
};

struct TsdfVoxel {
    float tsdf_w = 0.0f;
    float weight = 0.0f;
    float r_w = 0.0f;
    float g_w = 0.0f;
    float b_w = 0.0f;
    float color_w = 0.0f;
    float ground_w = 0.0f;
    float smooth_tsdf = 0.0f;
};

struct TsdfBrick {
    int bx = 0;
    int by = 0;
    int bz = 0;
    std::array<TsdfVoxel, 512> v{};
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

// Estimates empirical median 6th-nearest-neighbor surface spacing (invariant to TSDF voxel resolution).
float estimate_median_6nn_spacing(const std::vector<WorkingPoint>& pts) {
    const std::size_t n = pts.size();
    if (n < 8) return 0.05f;
    const std::size_t samples = std::min<std::size_t>(n, 220);
    const std::size_t stride = std::max<std::size_t>(1, n / samples);
    const std::size_t k_target = std::min<std::size_t>(6, n - 1);

    std::vector<float> d6_vals;
    d6_vals.reserve(samples);
    std::array<float, 7> best{};

    for (std::size_t s = 0; s < n && d6_vals.size() < samples; s += stride) {
        const glm::vec3 p = pts[s].pos;
        best.fill(1e30f);
        for (std::size_t j = 0; j < n; ++j) {
            if (j == s) continue;
            const glm::vec3 d = pts[j].pos - p;
            const float d2 = glm::dot(d, d);
            if (d2 >= best[k_target]) continue;
            std::size_t pos = k_target;
            while (pos > 0 && d2 < best[pos - 1]) {
                best[pos] = best[pos - 1];
                --pos;
            }
            best[pos] = d2;
        }
        if (best[k_target] < 1e20f) {
            d6_vals.push_back(std::sqrt(best[k_target]));
        }
    }
    if (d6_vals.empty()) return 0.05f;
    const std::size_t mid = d6_vals.size() / 2;
    std::nth_element(d6_vals.begin(), d6_vals.begin() + static_cast<std::ptrdiff_t>(mid), d6_vals.end());
    return std::max(1e-4f, d6_vals[mid]);
}

// Joint Statistical Outlier Removal (SOR) + local PCA coherent normal estimation + gentle MLS projection.
// Uses empirical cloud spacing so valid surfaces are never over-filtered when TSDF resolution increases.
std::size_t clean_and_orient_point_cloud(std::vector<WorkingPoint>& pts,
                                         const std::vector<glm::vec3>& cams,
                                         float voxel_size,
                                         float med_d6,
                                         bool filter_outliers,
                                         bool reestimate_coherent,
                                         bool estimate_missing,
                                         const std::atomic<bool>* cancel_flag) {
    if (pts.size() < 16) return 0;

    const float search_r = std::max(voxel_size * 2.6f, med_d6 * 1.85f);
    // Exact 3x3x3 cell width >= search_r guarantees 100% neighbor recall with zero truncation!
    const float cell = std::max(search_r, 1e-3f);
    const float inv_cell = 1.0f / cell;
    const float r2_max = search_r * search_r;

    std::unordered_map<std::uint64_t, std::vector<std::size_t>, CellKeyHash> grid;
    grid.reserve(pts.size());
    for (std::size_t i = 0; i < pts.size(); ++i) {
        const int gx = static_cast<int>(std::floor(pts[i].pos.x * inv_cell));
        const int gy = static_cast<int>(std::floor(pts[i].pos.y * inv_cell));
        const int gz = static_cast<int>(std::floor(pts[i].pos.z * inv_cell));
        grid[pack_grid_key(gx, gy, gz)].push_back(i);
    }

    // Visit center cell (0,0,0) FIRST, then face, edge, and corner shells so bounded max-heap tightens immediately!
    static constexpr int kCellOffsets[27][3] = {
        {0, 0, 0},
        {-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1},
        {-1, -1, 0}, {1, -1, 0}, {-1, 1, 0}, {1, 1, 0},
        {-1, 0, -1}, {1, 0, -1}, {-1, 0, 1}, {1, 0, 1},
        {0, -1, -1}, {0, 1, -1}, {0, -1, 1}, {0, 1, 1},
        {-1, -1, -1}, {1, -1, -1}, {-1, 1, -1}, {1, 1, -1},
        {-1, -1, 1}, {1, -1, 1}, {-1, 1, 1}, {1, 1, 1}
    };
    constexpr std::size_t kMaxNbrs = 28;
    auto heap_cmp = [](const std::pair<float, std::size_t>& a, const std::pair<float, std::size_t>& b) noexcept {
        return a.first < b.first; // max-heap on squared distance
    };

    glm::vec3 centroid(0.0f);
    for (const auto& p : pts) centroid += p.pos;
    centroid /= static_cast<float>(pts.size());

    std::vector<WorkingPoint> oriented(pts.size());
    std::vector<float> mean_nbr_dist(pts.size(), -1.0f);
    std::vector<std::size_t> nbr_counts(pts.size(), 0);

    std::vector<std::pair<float, std::size_t>> nbr_pairs;
    nbr_pairs.reserve(kMaxNbrs + 1);
    std::vector<std::size_t> pca_nbrs;
    pca_nbrs.reserve(kMaxNbrs);

    for (std::size_t i = 0; i < pts.size(); ++i) {
        if ((i & 4095u) == 0u && is_cancelled(cancel_flag)) {
            return 0;
        }
        const WorkingPoint& src = pts[i];
        WorkingPoint dst = src;

        const int gx = static_cast<int>(std::floor(src.pos.x * inv_cell));
        const int gy = static_cast<int>(std::floor(src.pos.y * inv_cell));
        const int gz = static_cast<int>(std::floor(src.pos.z * inv_cell));

        nbr_pairs.clear();
        float cur_r2_max = r2_max;
        for (const auto& off : kCellOffsets) {
            auto it = grid.find(pack_grid_key(gx + off[0], gy + off[1], gz + off[2]));
            if (it == grid.end()) continue;
            for (std::size_t j : it->second) {
                const glm::vec3 d = pts[j].pos - src.pos;
                const float d2 = glm::dot(d, d);
                if (d2 > cur_r2_max) continue;
                if (nbr_pairs.size() < kMaxNbrs) {
                    nbr_pairs.emplace_back(d2, j);
                    std::push_heap(nbr_pairs.begin(), nbr_pairs.end(), heap_cmp);
                    if (nbr_pairs.size() == kMaxNbrs) {
                        cur_r2_max = nbr_pairs.front().first;
                    }
                } else {
                    std::pop_heap(nbr_pairs.begin(), nbr_pairs.end(), heap_cmp);
                    nbr_pairs.back() = {d2, j};
                    std::push_heap(nbr_pairs.begin(), nbr_pairs.end(), heap_cmp);
                    cur_r2_max = nbr_pairs.front().first;
                }
            }
        }

        nbr_counts[i] = nbr_pairs.size();
        if (nbr_pairs.size() >= 3) {
            float dsum = 0.0f;
            int dcnt = 0;
            for (const auto& [d2, j] : nbr_pairs) {
                if (j == i) continue;
                dsum += std::sqrt(d2);
                ++dcnt;
            }
            if (dcnt > 0) {
                mean_nbr_dist[i] = dsum / static_cast<float>(dcnt);
                dst.local_spacing = mean_nbr_dist[i];
            }
        }

        // Compute outward reference direction only for points lacking a valid MVS normal
        glm::vec3 view_dir(0.0f, 1.0f, 0.0f);
        if (!src.has_normal) {
            if (!cams.empty()) {
                float best_d2 = 1e30f;
                glm::vec3 best_cam = cams[0];
                for (const auto& c : cams) {
                    const glm::vec3 dv = c - src.pos;
                    const float d2 = glm::dot(dv, dv);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_cam = c;
                    }
                }
                const glm::vec3 dv = best_cam - src.pos;
                const float l = glm::length(dv);
                if (l > 1e-6f) view_dir = dv / l;
            } else {
                const glm::vec3 dv = src.pos - centroid;
                const float l = glm::length(dv);
                if (l > 1e-6f) view_dir = dv / l;
            }
        }

        // Filter PCA/MLS neighbors to same-hemisphere when MVS normal is present so thin opposing faces never mix!
        pca_nbrs.clear();
        for (const auto& [_, j] : nbr_pairs) {
            if (src.has_normal && pts[j].has_normal && glm::dot(pts[j].normal, src.normal) < 0.25f) {
                continue;
            }
            pca_nbrs.push_back(j);
        }

        const bool need_pca = reestimate_coherent || (!src.has_normal && estimate_missing);
        if (need_pca && pca_nbrs.size() >= 6) {
            glm::dvec3 mean(0.0);
            glm::vec3 mvs_n_sum(0.0f);
            float mvs_n_w = 0.0f;

            for (std::size_t j : pca_nbrs) {
                const auto& q = pts[j];
                mean += glm::dvec3(q.pos);
                if (q.has_normal) {
                    mvs_n_sum += q.normal * q.weight;
                    mvs_n_w += q.weight;
                }
            }
            const double inv_n = 1.0 / static_cast<double>(pca_nbrs.size());
            mean *= inv_n;

            double cov[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (std::size_t j : pca_nbrs) {
                const glm::dvec3 d = glm::dvec3(pts[j].pos) - mean;
                cov[0] += d.x * d.x;
                cov[1] += d.x * d.y;
                cov[2] += d.x * d.z;
                cov[3] += d.y * d.y;
                cov[4] += d.y * d.z;
                cov[5] += d.z * d.z;
            }
            glm::vec3 n_pca = smallest_eigenvector_sym3(cov);

            if (src.has_normal) {
                // Strictly respect MVS outward orientation (never let a camera behind a thin wall flip the normal!)
                if (glm::dot(n_pca, src.normal) < 0.0f) n_pca = -n_pca;
                const glm::vec3 blended = 0.68f * n_pca + 0.32f * src.normal;
                const float bl = glm::length(blended);
                dst.normal = (bl > 1e-5f) ? (blended / bl) : src.normal;
                dst.has_normal = true;
            } else {
                glm::vec3 orient_ref = view_dir * 0.75f;
                if (mvs_n_w > 1e-4f) {
                    const float ml = glm::length(mvs_n_sum);
                    if (ml > 1e-4f) orient_ref += (mvs_n_sum / ml) * 1.0f;
                }
                if (glm::length(orient_ref) > 1e-4f && glm::dot(n_pca, orient_ref) < 0.0f) {
                    n_pca = -n_pca;
                }
                dst.normal = n_pca;
                dst.has_normal = true;
            }

            if (reestimate_coherent && pca_nbrs.size() >= 8) {
                const glm::vec3 mean_f(mean);
                const float signed_off = glm::dot(mean_f - dst.pos, dst.normal);
                const float max_shift = std::max(voxel_size * 0.75f, med_d6 * 0.45f);
                const float clamped_off = std::clamp(signed_off, -max_shift, max_shift);
                dst.pos += 0.35f * clamped_off * dst.normal;
                // Keep authentic sharp point RGB color (do NOT pre-blur colors before TSDF!)
            }
        } else if (!src.has_normal && estimate_missing) {
            dst.normal = view_dir;
            dst.has_normal = true;
        }

        oriented[i] = dst;
    }

    if (!filter_outliers) {
        pts.swap(oriented);
        return 0;
    }

    // Statistical Outlier Removal (SOR): only discard truly isolated points or > mu + 2.2 * sigma
    double sum_d = 0.0;
    double sum_d2 = 0.0;
    std::size_t valid_d = 0;
    for (float md : mean_nbr_dist) {
        if (md > 0.0f) {
            sum_d += static_cast<double>(md);
            sum_d2 += static_cast<double>(md) * static_cast<double>(md);
            ++valid_d;
        }
    }
    float max_allowed_d = search_r;
    if (valid_d >= 16) {
        const double mu = sum_d / static_cast<double>(valid_d);
        const double var = std::max(0.0, (sum_d2 / static_cast<double>(valid_d)) - mu * mu);
        max_allowed_d = static_cast<float>(mu + 2.2 * std::sqrt(var));
    }

    std::vector<WorkingPoint> cleaned;
    cleaned.reserve(pts.size());
    for (std::size_t i = 0; i < pts.size(); ++i) {
        if (nbr_counts[i] <= 2) continue; // Isolated 1-2 pt floating speck
        if (mean_nbr_dist[i] > 0.0f && mean_nbr_dist[i] > max_allowed_d) continue;
        cleaned.push_back(oriented[i]);
    }

    if (cleaned.size() >= std::max<std::size_t>(16, pts.size() / 2)) {
        const std::size_t removed = pts.size() - cleaned.size();
        pts.swap(cleaned);
        return removed;
    }
    pts.swap(oriented);
    return 0;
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

void prune_small_mesh_components(MeshPreview& mesh, std::vector<float>& vert_ground_ratio) {
    const std::size_t nv = mesh.vertices.size();
    const std::size_t nf = mesh.indices.size() / 3;
    if (nv < 12 || nf < 24) return;

    std::vector<std::vector<std::uint32_t>> adj(nv);
    for (std::size_t f = 0; f < nf; ++f) {
        const std::uint32_t a = mesh.indices[f * 3 + 0];
        const std::uint32_t b = mesh.indices[f * 3 + 1];
        const std::uint32_t c = mesh.indices[f * 3 + 2];
        if (a >= nv || b >= nv || c >= nv) continue;
        adj[a].push_back(b); adj[a].push_back(c);
        adj[b].push_back(a); adj[b].push_back(c);
        adj[c].push_back(a); adj[c].push_back(b);
    }

    std::vector<int> vcomp(nv, -1);
    std::vector<std::size_t> comp_tris;
    std::queue<std::uint32_t> q;
    int next_comp = 0;

    for (std::size_t v = 0; v < nv; ++v) {
        if (vcomp[v] >= 0 || adj[v].empty()) continue;
        const int cid = next_comp++;
        vcomp[v] = cid;
        q.push(static_cast<std::uint32_t>(v));
        while (!q.empty()) {
            const std::uint32_t u = q.front();
            q.pop();
            for (std::uint32_t nb : adj[u]) {
                if (vcomp[nb] < 0) {
                    vcomp[nb] = cid;
                    q.push(nb);
                }
            }
        }
    }
    comp_tris.assign(static_cast<std::size_t>(next_comp), 0);
    for (std::size_t f = 0; f < nf; ++f) {
        const std::uint32_t a = mesh.indices[f * 3 + 0];
        if (a < nv && vcomp[a] >= 0) {
            comp_tris[static_cast<std::size_t>(vcomp[a])] += 1;
        }
    }

    std::size_t max_tris = 0;
    for (std::size_t tc : comp_tris) max_tris = std::max(max_tris, tc);
    const std::size_t min_keep = (next_comp <= 1)
        ? 1u
        : std::max<std::size_t>(12, std::min<std::size_t>(40, max_tris / 200));

    std::vector<bool> keep_comp(static_cast<std::size_t>(next_comp), false);
    for (int c = 0; c < next_comp; ++c) {
        if (comp_tris[static_cast<std::size_t>(c)] >= min_keep) {
            keep_comp[static_cast<std::size_t>(c)] = true;
        }
    }

    constexpr std::uint32_t kUnused = 0xFFFFFFFFu;
    std::vector<std::uint32_t> remap(nv, kUnused);
    MeshPreview clean;
    std::vector<float> clean_gnd;
    clean.vertices.reserve(nv);
    clean.colors.reserve(nv);
    clean.indices.reserve(mesh.indices.size());
    clean_gnd.reserve(nv);

    auto map_v = [&](std::uint32_t old_v) -> std::uint32_t {
        if (remap[old_v] == kUnused) {
            remap[old_v] = static_cast<std::uint32_t>(clean.vertices.size());
            clean.vertices.push_back(mesh.vertices[old_v]);
            if (old_v < mesh.colors.size()) clean.colors.push_back(mesh.colors[old_v]);
            if (old_v < vert_ground_ratio.size()) clean_gnd.push_back(vert_ground_ratio[old_v]);
        }
        return remap[old_v];
    };

    for (std::size_t f = 0; f < nf; ++f) {
        const std::uint32_t a = mesh.indices[f * 3 + 0];
        const std::uint32_t b = mesh.indices[f * 3 + 1];
        const std::uint32_t c = mesh.indices[f * 3 + 2];
        if (a >= nv || b >= nv || c >= nv) continue;
        const int cid = vcomp[a];
        if (cid < 0 || !keep_comp[static_cast<std::size_t>(cid)]) continue;
        clean.indices.push_back(map_v(a));
        clean.indices.push_back(map_v(b));
        clean.indices.push_back(map_v(c));
    }

    if (clean.indices.size() >= 3) {
        mesh = std::move(clean);
        vert_ground_ratio = std::move(clean_gnd);
    }
}

// Closes small manifold interior holes (3..max_loop_edges) via a smooth centroid fan matching surrounding CCW winding!
void fill_small_mesh_holes(MeshPreview& mesh, std::vector<float>& vert_ground_ratio, std::size_t max_loop_edges = 16) {
    const std::size_t nv = mesh.vertices.size();
    const std::size_t nf = mesh.indices.size() / 3;
    if (nv < 3 || nf < 1) return;

    auto pack_dir_edge = [](std::uint32_t u, std::uint32_t v) noexcept -> std::uint64_t {
        return (static_cast<std::uint64_t>(u) << 32) | static_cast<std::uint64_t>(v);
    };
    std::unordered_map<std::uint64_t, std::uint32_t> dir_edges;
    dir_edges.reserve(nf * 3);
    for (std::size_t f = 0; f < nf; ++f) {
        const std::uint32_t a = mesh.indices[f * 3 + 0];
        const std::uint32_t b = mesh.indices[f * 3 + 1];
        const std::uint32_t c = mesh.indices[f * 3 + 2];
        if (a >= nv || b >= nv || c >= nv) continue;
        dir_edges[pack_dir_edge(a, b)] += 1;
        dir_edges[pack_dir_edge(b, c)] += 1;
        dir_edges[pack_dir_edge(c, a)] += 1;
    }

    // Boundary half-edge (u -> v) has no reverse (v -> u). Walking the hole uses reverse direction (v -> u).
    std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> bnd_next;
    for (const auto& [ek, cnt] : dir_edges) {
        if (cnt != 1) continue;
        const std::uint32_t u = static_cast<std::uint32_t>(ek >> 32);
        const std::uint32_t v = static_cast<std::uint32_t>(ek & 0xFFFFFFFFULL);
        if (dir_edges.find(pack_dir_edge(v, u)) == dir_edges.end()) {
            bnd_next[v].push_back(u);
        }
    }

    std::unordered_set<std::uint32_t> visited;
    visited.reserve(bnd_next.size());
    std::vector<std::uint32_t> loop;
    loop.reserve(max_loop_edges + 2);

    for (const auto& [start_v, outs] : bnd_next) {
        if (outs.size() != 1 || visited.count(start_v)) continue;
        loop.clear();
        std::uint32_t cur = start_v;
        bool closed_ok = false;
        while (loop.size() <= max_loop_edges) {
            if (visited.count(cur)) break;
            visited.insert(cur);
            loop.push_back(cur);
            auto it = bnd_next.find(cur);
            if (it == bnd_next.end() || it->second.size() != 1) break;
            const std::uint32_t nxt = it->second[0];
            if (nxt == start_v) {
                closed_ok = true;
                break;
            }
            cur = nxt;
        }
        if (!closed_ok || loop.size() < 3 || loop.size() > max_loop_edges) continue;

        if (loop.size() == 3) {
            mesh.indices.push_back(loop[0]);
            mesh.indices.push_back(loop[1]);
            mesh.indices.push_back(loop[2]);
            continue;
        }

        glm::vec3 c_pos(0.0f);
        glm::vec3 c_col(0.0f);
        float c_gnd = 0.0f;
        const bool has_col = (mesh.colors.size() == mesh.vertices.size());
        const bool has_gnd = (vert_ground_ratio.size() == mesh.vertices.size());
        for (std::uint32_t vid : loop) {
            c_pos += mesh.vertices[vid];
            if (has_col) c_col += mesh.colors[vid];
            if (has_gnd) c_gnd += vert_ground_ratio[vid];
        }
        const float inv_l = 1.0f / static_cast<float>(loop.size());
        c_pos *= inv_l;
        c_col *= inv_l;
        c_gnd *= inv_l;

        const std::uint32_t cid = static_cast<std::uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back(c_pos);
        if (has_col) mesh.colors.push_back(glm::clamp(c_col, glm::vec3(0.0f), glm::vec3(1.0f)));
        if (has_gnd) vert_ground_ratio.push_back(c_gnd);

        for (std::size_t k = 0; k < loop.size(); ++k) {
            const std::uint32_t va = loop[k];
            const std::uint32_t vb = loop[(k + 1) % loop.size()];
            mesh.indices.push_back(va);
            mesh.indices.push_back(vb);
            mesh.indices.push_back(cid);
        }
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

    auto pack_undir_edge = [](std::uint32_t u, std::uint32_t v) noexcept -> std::uint64_t {
        if (u > v) std::swap(u, v);
        return (static_cast<std::uint64_t>(u) << 32) | static_cast<std::uint64_t>(v);
    };

    std::vector<std::vector<std::uint32_t>> adj(nv);
    std::unordered_map<std::uint64_t, std::uint32_t> edge_face_cnt;
    edge_face_cnt.reserve(mesh.indices.size());
    for (std::size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
        const std::uint32_t a = mesh.indices[i + 0];
        const std::uint32_t b = mesh.indices[i + 1];
        const std::uint32_t c = mesh.indices[i + 2];
        if (a >= nv || b >= nv || c >= nv) continue;
        adj[a].push_back(b); adj[a].push_back(c);
        adj[b].push_back(a); adj[b].push_back(c);
        adj[c].push_back(a); adj[c].push_back(b);
        edge_face_cnt[pack_undir_edge(a, b)] += 1;
        edge_face_cnt[pack_undir_edge(b, c)] += 1;
        edge_face_cnt[pack_undir_edge(c, a)] += 1;
    }
    for (auto& nb : adj) {
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }

    // Pin open-boundary vertices so Taubin smoothing NEVER retracts rims or widens holes!
    std::vector<std::uint8_t> is_boundary(nv, 0);
    for (const auto& [ek, cnt] : edge_face_cnt) {
        if (cnt == 1) {
            const std::uint32_t u = static_cast<std::uint32_t>(ek >> 32);
            const std::uint32_t v = static_cast<std::uint32_t>(ek & 0xFFFFFFFFULL);
            is_boundary[u] = 1;
            is_boundary[v] = 1;
        }
    }

    recompute_vertex_normals(mesh);

    const int iters = std::clamp(iterations, 0, 24);
    const float lambda = 0.50f;
    const float mu = -0.52f;
    std::vector<glm::vec3> next_pos(nv);

    auto taubin_step = [&](float factor) {
        for (std::size_t i = 0; i < nv; ++i) {
            const auto& nb = adj[i];
            if (nb.empty() || is_boundary[i]) {
                next_pos[i] = mesh.vertices[i];
                continue;
            }
            const glm::vec3 ni = mesh.normals[i];
            glm::vec3 avg(0.0f);
            float wsum = 0.0f;
            for (std::uint32_t j : nb) {
                const float nd = std::max(0.0f, glm::dot(ni, mesh.normals[j]));
                const float w = 0.12f + 0.88f * nd * nd;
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
                    const float blend = is_gnd ? 0.55f : 0.32f;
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

    report_prog(progress, 0.03f, "Malla 3D (TSDF)", "Validando nube de puntos...");

    std::vector<WorkingPoint> pts;
    pts.reserve(points.size());
    for (const auto& pt : points) {
        if (!std::isfinite(pt.position.x) || !std::isfinite(pt.position.y) || !std::isfinite(pt.position.z)) continue;
        WorkingPoint wp;
        wp.pos = glm::vec3(pt.position);
        wp.color = glm::clamp(pt.color, glm::vec3(0.0f), glm::vec3(1.0f));
        wp.weight = std::clamp(pt.confidence, 0.25f, 2.0f);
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

    // Helper to compute robust percentile AABB
    auto compute_percentile_aabb = [&](std::size_t denom, glm::vec3& out_min, glm::vec3& out_max) {
        std::vector<float> xs, ys, zs;
        xs.reserve(pts.size());
        ys.reserve(pts.size());
        zs.reserve(pts.size());
        for (const auto& p : pts) {
            xs.push_back(p.pos.x);
            ys.push_back(p.pos.y);
            zs.push_back(p.pos.z);
        }
        const std::size_t q_lo = pts.size() / denom;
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

        out_min = glm::vec3(min_x, min_y, min_z);
        out_max = glm::vec3(max_x, max_y, max_z);
    };

    glm::vec3 bmin(0.0f), bmax(0.0f);
    compute_percentile_aabb(50, bmin, bmax);
    const glm::vec3 init_ext = glm::max(bmax - bmin, glm::vec3(1e-3f));
    const float init_max_ext = std::max({init_ext.x, init_ext.y, init_ext.z});
    if (init_max_ext < 1e-4f) {
        out.error = "La nube de puntos tiene extensión degenerada.";
        return out;
    }

    const int target_res = std::clamp(opts.grid_resolution, 24, 512);
    const float init_voxel_size = init_max_ext / static_cast<float>(target_res);

    // Measure empirical surface point spacing (fast 220-sample 6-NN) so SOR & TSDF splat never punch holes!
    const float med_d6 = estimate_median_6nn_spacing(pts);

    // Step 1: Statistical Outlier Removal + Coherent local-PCA normals + per-point local_spacing BEFORE finalizing AABB!
    if (opts.filter_outliers || opts.reestimate_coherent_normals || opts.estimate_missing_normals) {
        report_prog(progress, 0.14f, "Malla 3D (Normales PCA)",
                    "Filtrando ruido SOR y suavizando normales (" + std::to_string(pts.size()) + " pts)...");
        std::vector<glm::vec3> cams_f;
        cams_f.reserve(camera_centers.size());
        for (const auto& c : camera_centers) cams_f.emplace_back(c);
        out.outliers_removed = clean_and_orient_point_cloud(
            pts, cams_f, init_voxel_size, med_d6,
            opts.filter_outliers, opts.reestimate_coherent_normals, opts.estimate_missing_normals,
            cancel_flag);
    }
    out.input_points_used = pts.size();

    if (is_cancelled(cancel_flag)) {
        out.cancelled = true;
        out.summary = "Reconstrucción de malla cancelada.";
        return out;
    }

    // Recompute tight post-SOR bounds (0.3%..99.7% percentile) so valid peripheral walls/floors are never clipped!
    compute_percentile_aabb(333, bmin, bmax);
    const glm::vec3 raw_ext = glm::max(bmax - bmin, glm::vec3(1e-3f));
    const float max_ext = std::max({raw_ext.x, raw_ext.y, raw_ext.z});
    if (max_ext < 1e-4f) {
        out.error = "La nube de puntos tiene extensión degenerada.";
        return out;
    }

    // Sparse 8x8x8 brick TSDF: zero memory in empty air!
    // Automatically tightens voxel size on wide outdoor scans (e.g. Monstree park + hero trunk) down to surface detail!
    float voxel_size = max_ext / static_cast<float>(target_res);
    if (target_res >= 128 && pts.size() >= 25000 && med_d6 > 1e-4f && voxel_size > med_d6 * 1.15f) {
        const float max_effective_res = std::min(640.0f, static_cast<float>(target_res) * 3.0f);
        const float detail_vs = std::max(med_d6 * 0.90f, max_ext / max_effective_res);
        voxel_size = std::min(voxel_size, detail_vs);
    }
    const glm::vec3 pad = glm::max(raw_ext * 0.03f, glm::vec3(voxel_size * 4.0f));
    bmin -= pad;
    bmax += pad;

    const glm::vec3 ext = bmax - bmin;
    const int nx = std::max(8, static_cast<int>(std::ceil(ext.x / voxel_size)) + 2);
    const int ny = std::max(8, static_cast<int>(std::ceil(ext.y / voxel_size)) + 2);
    const int nz = std::max(8, static_cast<int>(std::ceil(ext.z / voxel_size)) + 2);
    const float surf_spacing = std::max(voxel_size * 0.85f, med_d6 / 1.45f);

    // Step 2: Splat oriented points into Sparse 8x8x8 Voxel-Brick TSDF (zero empty-air allocation!)
    report_prog(progress, 0.30f, "Malla 3D (TSDF Disperso)",
                "Integrando " + std::to_string(pts.size()) + " pts en rejilla dispersa " +
                std::to_string(nx) + "x" + std::to_string(ny) + "x" + std::to_string(nz) + "...");

    std::unordered_map<std::uint64_t, std::unique_ptr<TsdfBrick>, CellKeyHash> bricks;
    bricks.reserve(std::min<std::size_t>(pts.size() / 6 + 256, 32768));

    auto get_or_create_brick = [&](int bx, int by, int bz) -> TsdfBrick* {
        const std::uint64_t key = pack_grid_key(bx, by, bz);
        auto it = bricks.find(key);
        if (it != bricks.end()) return it->second.get();
        auto nb = std::make_unique<TsdfBrick>();
        nb->bx = bx; nb->by = by; nb->bz = bz;
        TsdfBrick* ptr = nb.get();
        bricks.emplace(key, std::move(nb));
        return ptr;
    };
    auto find_voxel = [&](int x, int y, int z) noexcept -> const TsdfVoxel* {
        if (x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz) return nullptr;
        auto it = bricks.find(pack_grid_key(x >> 3, y >> 3, z >> 3));
        if (it == bricks.end()) return nullptr;
        return &it->second->v[((z & 7) << 6) | ((y & 7) << 3) | (x & 7)];
    };

    const bool sparse_input = (pts.size() < 10000);
    const float trunc_vox = std::max(1.8f, sparse_input ? std::max(opts.trunc_voxels, 3.0f) : opts.trunc_voxels);
    const float tang_vox = std::max(1.3f, sparse_input ? std::max(opts.tangential_voxels, 2.35f) : opts.tangential_voxels);
    const float trunc_base = std::min(voxel_size * 4.5f, std::max(trunc_vox * voxel_size, surf_spacing * 1.80f));
    const float rad_perp_base = std::min(voxel_size * 4.5f, std::max(tang_vox * voxel_size, surf_spacing * 1.55f));
    const float rad_perp_cap = voxel_size * 4.2f;
    const float inv_color_sigma2 = 1.0f / (0.65f * voxel_size * 0.65f * voxel_size);
    const float inv_vs = 1.0f / voxel_size;

    for (std::size_t pi = 0; pi < pts.size(); ++pi) {
        if ((pi & 4095u) == 0u && is_cancelled(cancel_flag)) {
            out.cancelled = true;
            out.summary = "Reconstrucción de malla cancelada.";
            return out;
        }
        const auto& p = pts[pi];
        const float rad_perp_i = (p.local_spacing > 1e-5f)
            ? std::clamp(p.local_spacing * 1.55f, rad_perp_base, rad_perp_cap)
            : rad_perp_base;
        const float rad_perp2 = rad_perp_i * rad_perp_i;
        const float inv_2sigma2 = 0.5f / (rad_perp2 * 0.42f);
        const float trunc_front = trunc_base;
        const float trunc_back = std::min(trunc_base, std::max(voxel_size * 1.75f, rad_perp_i * 0.90f));
        const int reach = std::min(5, static_cast<int>(std::ceil(std::max(trunc_front, rad_perp_i) * inv_vs)));

        const float fx = (p.pos.x - bmin.x) * inv_vs;
        const float fy = (p.pos.y - bmin.y) * inv_vs;
        const float fz = (p.pos.z - bmin.z) * inv_vs;
        const int cx = static_cast<int>(std::floor(fx));
        const int cy = static_cast<int>(std::floor(fy));
        const int cz = static_cast<int>(std::floor(fz));
        if (cx < -reach || cx >= nx + reach || cy < -reach || cy >= ny + reach || cz < -reach || cz >= nz + reach) {
            continue;
        }

        const int x0 = std::max(0, cx - reach);
        const int x1 = std::min(nx - 1, cx + reach + 1);
        const int y0 = std::max(0, cy - reach);
        const int y1 = std::min(ny - 1, cy + reach + 1);
        const int z0 = std::max(0, cz - reach);
        const int z1 = std::min(nz - 1, cz + reach + 1);

        int cached_bx = -1, cached_by = -1, cached_bz = -1;
        TsdfBrick* cached_brick = nullptr;

        for (int z = z0; z <= z1; ++z) {
            const float vz = bmin.z + static_cast<float>(z) * voxel_size;
            const float dz = vz - p.pos.z;
            const int bz = z >> 3;
            const int lz_off = (z & 7) << 6;
            for (int y = y0; y <= y1; ++y) {
                const float vy = bmin.y + static_cast<float>(y) * voxel_size;
                const float dy = vy - p.pos.y;
                const int by = y >> 3;
                const int lyz_off = lz_off | ((y & 7) << 3);
                for (int x = x0; x <= x1; ++x) {
                    const float vx = bmin.x + static_cast<float>(x) * voxel_size;
                    const float dx = vx - p.pos.x;

                    const float sd = dx * p.normal.x + dy * p.normal.y + dz * p.normal.z;
                    if (sd > trunc_front || sd < -trunc_back) continue;

                    const float px = dx - sd * p.normal.x;
                    const float py = dy - sd * p.normal.y;
                    const float pz = dz - sd * p.normal.z;
                    const float perp2 = px * px + py * py + pz * pz;
                    if (perp2 > rad_perp2) continue;

                    const int bx = x >> 3;
                    if (bx != cached_bx || by != cached_by || bz != cached_bz) {
                        cached_brick = get_or_create_brick(bx, by, bz);
                        cached_bx = bx; cached_by = by; cached_bz = bz;
                    }

                    const float u_n = (sd >= 0.0f) ? (sd / trunc_front) : (-sd / trunc_back);
                    const float tsdf = std::clamp(sd / trunc_front, -1.0f, 1.0f);
                    const float w_n = (1.0f - u_n) * (1.0f - u_n);
                    const float w = p.weight * std::exp(-perp2 * inv_2sigma2) * (0.05f + 0.95f * w_n);
                    const float cw = w * std::exp(-sd * sd * inv_color_sigma2);
                    TsdfVoxel& cell = cached_brick->v[static_cast<std::size_t>(lyz_off | (x & 7))];
                    cell.tsdf_w += w * tsdf;
                    cell.weight += w;
                    cell.r_w += cw * p.color.r;
                    cell.g_w += cw * p.color.g;
                    cell.b_w += cw * p.color.b;
                    cell.color_w += cw;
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

    // Step 3: Sparse 1-voxel micro-gap bridging + 3x3x3 weighted Gaussian TSDF scalar pre-smoothing
    report_prog(progress, 0.48f, "Malla 3D (Volumen)", "Suavizando campo volumétrico TSDF disperso...");
    const float min_corner_w = (pts.size() >= 8000) ? 0.035f : 0.015f;
    {
        auto lookup_in_or_out = [&](const TsdfBrick& brk, int lx, int ly, int lz, int x, int y, int z) noexcept -> const TsdfVoxel* {
            if (static_cast<unsigned>(lx) < 8u && static_cast<unsigned>(ly) < 8u && static_cast<unsigned>(lz) < 8u) {
                return &brk.v[static_cast<std::size_t>((lz << 6) | (ly << 3) | lx)];
            }
            return find_voxel(x, y, z);
        };

        struct GapFill {
            TsdfVoxel* cell;
            float tsdf;
            glm::vec3 col;
            float gnd;
        };
        std::vector<GapFill> fills;
        for (auto& [_, brk_ptr] : bricks) {
            TsdfBrick& brk = *brk_ptr;
            const int x_base = brk.bx << 3;
            const int y_base = brk.by << 3;
            const int z_base = brk.bz << 3;
            for (int lz = 0; lz < 8; ++lz) {
                const int z = z_base + lz;
                if (z < 1 || z >= nz - 1) continue;
                for (int ly = 0; ly < 8; ++ly) {
                    const int y = y_base + ly;
                    if (y < 1 || y >= ny - 1) continue;
                    for (int lx = 0; lx < 8; ++lx) {
                        const int x = x_base + lx;
                        if (x < 1 || x >= nx - 1) continue;
                        TsdfVoxel& cv = brk.v[static_cast<std::size_t>((lz << 6) | (ly << 3) | lx)];
                        if (cv.weight >= min_corner_w) continue;

                        int valid_nb = 0;
                        float t_sum = 0.0f, g_sum = 0.0f, w_sum = 0.0f;
                        glm::vec3 c_sum(0.0f);
                        for (int dz = -1; dz <= 1; ++dz) {
                            for (int dy = -1; dy <= 1; ++dy) {
                                for (int dx = -1; dx <= 1; ++dx) {
                                    if (dx == 0 && dy == 0 && dz == 0) continue;
                                    const TsdfVoxel* nb = lookup_in_or_out(brk, lx + dx, ly + dy, lz + dz, x + dx, y + dy, z + dz);
                                    if (!nb || nb->weight < min_corner_w) continue;
                                    ++valid_nb;
                                    const float nw = std::min(nb->weight, 2.0f);
                                    t_sum += (nb->tsdf_w / nb->weight) * nw;
                                    g_sum += (nb->ground_w / nb->weight) * nw;
                                    if (nb->color_w > 1e-6f) {
                                        c_sum += glm::vec3(nb->r_w, nb->g_w, nb->b_w) * (nw / nb->color_w);
                                    }
                                    w_sum += nw;
                                }
                            }
                        }
                        if (valid_nb >= 13 && w_sum > 1e-6f) {
                            fills.push_back({&cv, t_sum / w_sum, c_sum / w_sum, g_sum / w_sum});
                        }
                    }
                }
            }
        }
        const float fill_w = min_corner_w * 1.15f;
        for (const auto& gf : fills) {
            TsdfVoxel& c = *gf.cell;
            c.tsdf_w = gf.tsdf * fill_w;
            c.weight = fill_w;
            c.r_w = gf.col.r * fill_w;
            c.g_w = gf.col.g * fill_w;
            c.b_w = gf.col.b * fill_w;
            c.color_w = fill_w;
            c.ground_w = gf.gnd * fill_w;
        }

        const float active_w = min_corner_w * 0.4f;
        for (auto& [_, brk_ptr] : bricks) {
            TsdfBrick& brk = *brk_ptr;
            const int x_base = brk.bx << 3;
            const int y_base = brk.by << 3;
            const int z_base = brk.bz << 3;
            for (int lz = 0; lz < 8; ++lz) {
                const int z = z_base + lz;
                if (z < 1 || z >= nz - 1) continue;
                for (int ly = 0; ly < 8; ++ly) {
                    const int y = y_base + ly;
                    if (y < 1 || y >= ny - 1) continue;
                    for (int lx = 0; lx < 8; ++lx) {
                        const int x = x_base + lx;
                        if (x < 1 || x >= nx - 1) continue;
                        TsdfVoxel& c = brk.v[static_cast<std::size_t>((lz << 6) | (ly << 3) | lx)];
                        if (c.weight < active_w) continue;

                        float num = 0.0f;
                        float den = 0.0f;
                        for (int dz = -1; dz <= 1; ++dz) {
                            const float wz = (dz == 0) ? 2.0f : 1.0f;
                            for (int dy = -1; dy <= 1; ++dy) {
                                const float wzy = wz * ((dy == 0) ? 2.0f : 1.0f);
                                for (int dx = -1; dx <= 1; ++dx) {
                                    const TsdfVoxel* nb = lookup_in_or_out(brk, lx + dx, ly + dy, lz + dz, x + dx, y + dy, z + dz);
                                    if (!nb || nb->weight < active_w) continue;
                                    const float wk = wzy * ((dx == 0) ? 2.0f : 1.0f);
                                    const float nb_tsdf = nb->tsdf_w / nb->weight;
                                    const float wtot = wk * std::min(nb->weight, 4.0f);
                                    num += wtot * nb_tsdf;
                                    den += wtot;
                                }
                            }
                        }
                        c.smooth_tsdf = (den > 1e-6f) ? (num / den) : (c.tsdf_w / c.weight);
                    }
                }
            }
        }
        for (auto& [_, brk_ptr] : bricks) {
            TsdfBrick& brk = *brk_ptr;
            const int x_base = brk.bx << 3;
            const int y_base = brk.by << 3;
            const int z_base = brk.bz << 3;
            for (int lz = 0; lz < 8; ++lz) {
                const int z = z_base + lz;
                if (z < 1 || z >= nz - 1) continue;
                for (int ly = 0; ly < 8; ++ly) {
                    const int y = y_base + ly;
                    if (y < 1 || y >= ny - 1) continue;
                    for (int lx = 0; lx < 8; ++lx) {
                        const int x = x_base + lx;
                        if (x < 1 || x >= nx - 1) continue;
                        TsdfVoxel& c = brk.v[static_cast<std::size_t>((lz << 6) | (ly << 3) | lx)];
                        if (c.weight >= active_w) {
                            c.tsdf_w = c.smooth_tsdf * c.weight;
                        }
                    }
                }
            }
        }
    }

    // Step 4: Sparse Dual Surface Nets iso-surface extraction (iterates ONLY occupied bricks!)
    report_prog(progress, 0.62f, "Malla 3D (Superficie)", "Extrayendo isosuperficie TSDF y colores RGB...");

    const int cx_n = nx - 1;
    const int cy_n = ny - 1;
    const int cz_n = nz - 1;
    constexpr std::uint32_t kNoVert = 0xFFFFFFFFu;
    std::unordered_map<std::uint64_t, std::uint32_t, CellKeyHash> cell_vert;
    cell_vert.reserve(pts.size() + 1024);

    static constexpr int kCornerOff[8][3] = {
        {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
        {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}
    };
    static constexpr int kCubeEdges[12][2] = {
        {0, 1}, {1, 2}, {2, 3}, {3, 0},
        {4, 5}, {5, 6}, {6, 7}, {7, 4},
        {0, 4}, {1, 5}, {2, 6}, {3, 7}
    };

    MeshPreview mesh;
    std::vector<float> vert_ground_ratio;

    std::size_t b_iter = 0;
    for (const auto& [_, brk_ptr] : bricks) {
        if ((b_iter++ & 63u) == 0u && is_cancelled(cancel_flag)) {
            out.cancelled = true;
            out.summary = "Reconstrucción de malla cancelada.";
            return out;
        }
        const TsdfBrick& brk = *brk_ptr;
        const int x_base = brk.bx << 3;
        const int y_base = brk.by << 3;
        const int z_base = brk.bz << 3;

        for (int lz = 0; lz < 8; ++lz) {
            const int z = z_base + lz;
            if (z < 0 || z >= cz_n) continue;
            for (int ly = 0; ly < 8; ++ly) {
                const int y = y_base + ly;
                if (y < 0 || y >= cy_n) continue;
                for (int lx = 0; lx < 8; ++lx) {
                    const int x = x_base + lx;
                    if (x < 0 || x >= cx_n) continue;

                    const TsdfVoxel& v0 = brk.v[static_cast<std::size_t>((lz << 6) | (ly << 3) | lx)];
                    if (v0.weight < min_corner_w) continue;

                    const bool inside_brick = (lx < 7 && ly < 7 && lz < 7);
                    float vals[8];
                    glm::vec3 cols[8];
                    float gnds[8];
                    int neg_cnt = 0;
                    bool valid = true;
                    for (int c = 0; c < 8; ++c) {
                        const TsdfVoxel* vp = inside_brick
                            ? &brk.v[static_cast<std::size_t>(((lz + kCornerOff[c][2]) << 6) |
                                                              ((ly + kCornerOff[c][1]) << 3) |
                                                              (lx + kCornerOff[c][0]))]
                            : find_voxel(x + kCornerOff[c][0], y + kCornerOff[c][1], z + kCornerOff[c][2]);
                        if (!vp || vp->weight < min_corner_w) {
                            valid = false;
                            break;
                        }
                        const float inv_w = 1.0f / vp->weight;
                        const float inv_cw = (vp->color_w > 1e-6f) ? (1.0f / vp->color_w) : inv_w;
                        vals[c] = vp->tsdf_w * inv_w;
                        cols[c] = glm::vec3(vp->r_w * inv_cw, vp->g_w * inv_cw, vp->b_w * inv_cw);
                        gnds[c] = vp->ground_w * inv_w;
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
                    cell_vert.emplace(pack_grid_key(x, y, z), vid);
                    mesh.vertices.push_back(world_p);
                    mesh.colors.push_back(rgb);
                    vert_ground_ratio.push_back(acc_gnd * inv_c);
                }
            }
        }
    }

    if (mesh.vertices.size() < 4) {
        out.error = "No se pudo extraer superficie continua del volumen TSDF (nube demasiado dispersa).";
        return out;
    }

    auto lookup_cv = [&](int x, int y, int z) noexcept -> std::uint32_t {
        auto it = cell_vert.find(pack_grid_key(x, y, z));
        return (it != cell_vert.end()) ? it->second : kNoVert;
    };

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

    for (const auto& [_, brk_ptr] : bricks) {
        const TsdfBrick& brk = *brk_ptr;
        const int x_base = brk.bx << 3;
        const int y_base = brk.by << 3;
        const int z_base = brk.bz << 3;
        for (int lz = 0; lz < 8; ++lz) {
            const int z = z_base + lz;
            if (z < 1 || z >= cz_n) continue;
            for (int ly = 0; ly < 8; ++ly) {
                const int y = y_base + ly;
                if (y < 1 || y >= cy_n) continue;
                for (int lx = 0; lx < 8; ++lx) {
                    const int x = x_base + lx;
                    if (x < 1 || x >= cx_n) continue;
                    const TsdfVoxel& va = brk.v[static_cast<std::size_t>((lz << 6) | (ly << 3) | lx)];
                    if (va.weight < min_corner_w) continue;
                    const bool a_neg = (va.tsdf_w < 0.0f);

                    if (x < cx_n) {
                        const TsdfVoxel* vb = (lx < 7)
                            ? &brk.v[static_cast<std::size_t>((lz << 6) | (ly << 3) | (lx + 1))]
                            : find_voxel(x + 1, y, z);
                        if (vb && vb->weight >= min_corner_w && a_neg != (vb->tsdf_w < 0.0f)) {
                            emit_quad(lookup_cv(x, y - 1, z - 1),
                                      lookup_cv(x, y,     z - 1),
                                      lookup_cv(x, y,     z    ),
                                      lookup_cv(x, y - 1, z    ),
                                      !a_neg);
                        }
                    }
                    if (y < cy_n) {
                        const TsdfVoxel* vb = (ly < 7)
                            ? &brk.v[static_cast<std::size_t>((lz << 6) | ((ly + 1) << 3) | lx)]
                            : find_voxel(x, y + 1, z);
                        if (vb && vb->weight >= min_corner_w && a_neg != (vb->tsdf_w < 0.0f)) {
                            emit_quad(lookup_cv(x - 1, y, z - 1),
                                      lookup_cv(x - 1, y, z    ),
                                      lookup_cv(x,     y, z    ),
                                      lookup_cv(x,     y, z - 1),
                                      !a_neg);
                        }
                    }
                    if (z < cz_n) {
                        const TsdfVoxel* vb = (lz < 7)
                            ? &brk.v[static_cast<std::size_t>(((lz + 1) << 6) | (ly << 3) | lx)]
                            : find_voxel(x, y, z + 1);
                        if (vb && vb->weight >= min_corner_w && a_neg != (vb->tsdf_w < 0.0f)) {
                            emit_quad(lookup_cv(x - 1, y - 1, z),
                                      lookup_cv(x,     y - 1, z),
                                      lookup_cv(x,     y,     z),
                                      lookup_cv(x - 1, y,     z),
                                      !a_neg);
                        }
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

    // Step 5: Remove tiny disconnected floating noise shards + compact orphan Surface Nets vertices
    if (opts.remove_small_components) {
        report_prog(progress, 0.78f, "Malla 3D (Limpieza)", "Eliminando fragmentos flotantes sueltos...");
        prune_small_mesh_components(mesh, vert_ground_ratio);
    }

    // Step 5.5: Close small manifold interior holes (<= 16 edges) before smoothing!
    fill_small_mesh_holes(mesh, vert_ground_ratio, 16);

    // Step 6: Boundary-pinned edge-preserving Taubin smoothing + flat-face / ground de-roughening
    report_prog(progress, 0.86f, "Malla 3D (Suavizado)",
                "Aplicando suavizado Taubin preservando aristas (" + std::to_string(mesh.indices.size() / 3) + " tris)...");
    smooth_mesh_edge_preserving_taubin(mesh, vert_ground_ratio, opts.taubin_iterations, opts.flatten_ground_planes);

    out.model.id = "mesh-reconstructed";
    out.model.name = "Malla 3D Reconstruida (TSDF)";
    out.model.layer = ModelLayer::StaticMain;
    out.model.preview = std::move(mesh);
    out.vertex_count = out.model.preview.vertices.size();
    out.triangle_count = out.model.preview.indices.size() / 3;
    out.voxel_size = voxel_size;
    out.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    out.success = true;

    char sbuf[256];
    std::snprintf(sbuf, sizeof(sbuf),
                  "Malla 3D lista: %zu vértices, %zu triángulos (%zu pts, -%zu ruido, rejilla %dx%dx%d) en %.1fs.",
                  out.vertex_count, out.triangle_count, out.input_points_used, out.outliers_removed,
                  nx, ny, nz, out.elapsed_seconds);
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
    const auto t0 = std::chrono::steady_clock::now();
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
    std::unordered_map<std::string, std::string> photo_island;
    for (const auto& isl : grp->environment.islands) {
        if (!isl.visible) hidden_islands.insert(isl.id);
        for (const auto& pid : isl.photo_ids) photo_island[pid] = isl.id;
    }

    // Partition points by island_id so each SfM island gets its OWN tight full-resolution TSDF volume!
    std::vector<std::string> island_order;
    std::unordered_map<std::string, std::vector<EnvironmentPoint>> pts_by_island;
    for (const auto& pt : grp->environment.points) {
        if (!opts.target_island_id.empty()) {
            if (pt.island_id != opts.target_island_id) continue;
        } else if (!pt.island_id.empty() && hidden_islands.count(pt.island_id)) {
            continue;
        }
        // Rule R-05: Honor semantic include_in_mesh policy
        if (!project.effective_policy(grp->id, pt.semantic_class).include_in_mesh) continue;

        auto& bucket = pts_by_island[pt.island_id];
        if (bucket.empty()) island_order.push_back(pt.island_id);
        bucket.push_back(pt);
    }

    std::unordered_map<std::string, std::vector<glm::dvec3>> cams_by_island;
    std::vector<glm::dvec3> all_cams;
    for (const auto& pid : grp->photo_ids) {
        const Photo* ph = project.find_photo(pid);
        if (ph && ph->computed_pose.has_value()) {
            all_cams.push_back(ph->computed_pose->position);
            if (auto it = photo_island.find(pid); it != photo_island.end()) {
                cams_by_island[it->second].push_back(ph->computed_pose->position);
            }
        }
    }

    // Sort islands largest-first so the primary island drives progress & resolution cleanly
    std::sort(island_order.begin(), island_order.end(), [&](const std::string& a, const std::string& b) {
        return pts_by_island[a].size() > pts_by_island[b].size();
    });

    // Drop buckets too tiny to form a mesh (< 16 pts)
    std::vector<std::string> valid_islands;
    for (const auto& iid : island_order) {
        if (pts_by_island[iid].size() >= 16) valid_islands.push_back(iid);
    }
    if (valid_islands.empty()) {
        out.error = "Se necesitan al menos 16 puntos 3D válidos para reconstruir una malla.";
        return out;
    }

    // Fast path: single island -> direct reconstruction
    if (valid_islands.size() == 1) {
        const std::string& iid = valid_islands[0];
        const auto& cams = cams_by_island.count(iid) ? cams_by_island[iid] : all_cams;
        out = reconstruct_from_points(pts_by_island[iid], cams, opts, cancel_flag, progress);
        out.group_id = grp->id;
        out.model.id = "mesh-reconstructed-" + grp->id;
        out.model.name = "Malla 3D — " + grp->name;
        return out;
    }

    // Multi-island path: reconstruct each island in its own tight TSDF volume and concatenate cleanly
    MeshPreview combined;
    std::size_t total_pts = 0;
    std::size_t total_outliers = 0;
    std::size_t built_islands = 0;

    for (std::size_t idx = 0; idx < valid_islands.size(); ++idx) {
        if (is_cancelled(cancel_flag)) {
            out.cancelled = true;
            out.summary = "Reconstrucción de malla cancelada.";
            return out;
        }
        const std::string& iid = valid_islands[idx];
        const auto& ipts = pts_by_island[iid];
        const auto& icams = cams_by_island.count(iid) ? cams_by_island[iid] : all_cams;

        // Scale grid resolution gently for tiny secondary islands so small islands stay crisp & fast
        MeshReconstructOptions sub_opts = opts;
        if (idx > 0 && ipts.size() < 2000) {
            sub_opts.grid_resolution = std::min(opts.grid_resolution, 80);
        }

        const float p_start = static_cast<float>(idx) / static_cast<float>(valid_islands.size());
        const float p_span = 1.0f / static_cast<float>(valid_islands.size());
        auto sub_cb = [&](const SfmProgress& sp) {
            report_prog(progress, p_start + sp.fraction * p_span,
                        sp.stage + " [" + std::to_string(idx + 1) + "/" + std::to_string(valid_islands.size()) + "]",
                        sp.detail);
        };

        MeshReconstructResult sub = reconstruct_from_points(ipts, icams, sub_opts, cancel_flag, sub_cb);
        if (sub.cancelled) {
            out.cancelled = true;
            out.summary = sub.summary;
            return out;
        }
        if (!sub.success) continue;

        const std::uint32_t v_off = static_cast<std::uint32_t>(combined.vertices.size());
        combined.vertices.insert(combined.vertices.end(), sub.model.preview.vertices.begin(), sub.model.preview.vertices.end());
        combined.normals.insert(combined.normals.end(), sub.model.preview.normals.begin(), sub.model.preview.normals.end());
        combined.colors.insert(combined.colors.end(), sub.model.preview.colors.begin(), sub.model.preview.colors.end());
        combined.indices.reserve(combined.indices.size() + sub.model.preview.indices.size());
        for (std::uint32_t ti : sub.model.preview.indices) {
            combined.indices.push_back(ti + v_off);
        }
        total_pts += sub.input_points_used;
        total_outliers += sub.outliers_removed;
        if (out.voxel_size <= 0.0f && sub.voxel_size > 0.0f) out.voxel_size = sub.voxel_size;
        ++built_islands;
        for (const auto& l : sub.logs) out.logs.push_back("[" + (iid.empty() ? "grupo" : iid) + "] " + l);
    }

    if (built_islands == 0 || combined.indices.size() < 3) {
        out.error = "No se pudo reconstruir superficie continua en ninguna isla visible.";
        return out;
    }

    out.group_id = grp->id;
    out.model.id = "mesh-reconstructed-" + grp->id;
    out.model.name = "Malla 3D — " + grp->name;
    out.model.layer = ModelLayer::StaticMain;
    out.model.preview = std::move(combined);
    out.input_points_used = total_pts;
    out.outliers_removed = total_outliers;
    out.vertex_count = out.model.preview.vertices.size();
    out.triangle_count = out.model.preview.indices.size() / 3;
    out.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    out.success = true;

    char sbuf[256];
    std::snprintf(sbuf, sizeof(sbuf),
                  "Malla 3D lista (%zu islas independientes): %zu vértices, %zu triángulos (%zu pts, -%zu ruido) en %.1fs.",
                  built_islands, out.vertex_count, out.triangle_count, out.input_points_used, out.outliers_removed,
                  out.elapsed_seconds);
    out.summary = sbuf;
    out.logs.push_back(out.summary);
    report_prog(progress, 1.0f, "Malla 3D completada", out.summary);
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
                     std::string* error_out,
                     const std::filesystem::path& texture_search_root) {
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
    const bool has_uvs = (mesh.uvs.size() == nv && !mesh.uvs.empty());

    // Write companion .MTL + copy baked PNG texture alongside OBJ when UVs & texture_path are present!
    std::string mtl_filename;
    if (has_uvs && !mesh.texture_path.empty()) {
        std::filesystem::path src_tex = path_from_utf8(mesh.texture_path);
        std::error_code copy_ec;
        if (src_tex.is_relative() && !std::filesystem::exists(src_tex, copy_ec)) {
            copy_ec.clear();
            if (!texture_search_root.empty() && std::filesystem::exists(texture_search_root / src_tex, copy_ec) && !copy_ec) {
                src_tex = texture_search_root / src_tex;
            } else {
                copy_ec.clear();
                if (out_path.has_parent_path() && std::filesystem::exists(out_path.parent_path() / src_tex, copy_ec) && !copy_ec) {
                    src_tex = out_path.parent_path() / src_tex;
                }
            }
        }
        std::filesystem::path dst_tex_name = src_tex.filename();
        if (dst_tex_name.empty()) dst_tex_name = out_path.stem().string() + "_albedo.png";
        const std::filesystem::path dst_tex = out_path.parent_path() / dst_tex_name;
        copy_ec.clear();
        if (std::filesystem::exists(src_tex, copy_ec) && !copy_ec) {
            const auto c_src = std::filesystem::weakly_canonical(src_tex, copy_ec);
            const auto c_dst = std::filesystem::weakly_canonical(dst_tex, copy_ec);
            if (c_src != c_dst) {
                std::filesystem::copy_file(src_tex, dst_tex, std::filesystem::copy_options::overwrite_existing, copy_ec);
            }
        }
        std::filesystem::path mtl_path = out_path;
        mtl_path.replace_extension(".mtl");
        mtl_filename = path_to_utf8(mtl_path.filename());
        std::ofstream mofs(mtl_path, std::ios::out | std::ios::binary | std::ios::trunc);
        if (mofs) {
            mofs << "# Material exported by Observe Photogrammetry\n";
            mofs << "newmtl ObservePhotogrammetryMat\n";
            mofs << "Ka 0.15 0.15 0.15\n";
            mofs << "Kd 1.00 1.00 1.00\n";
            mofs << "Ks 0.04 0.04 0.04\n";
            mofs << "Ns 12.0\n";
            mofs << "d 1.0\n";
            mofs << "illum 1\n";
            mofs << "map_Kd " << path_to_utf8(dst_tex_name) << "\n";
        }
    }

    std::string buf;
    buf.reserve(std::min<std::size_t>((nv + nf) * 72 + 256, 32 * 1024 * 1024));
    buf += "# Exported by Observe Photogrammetry\n";
    if (!mtl_filename.empty()) {
        buf += "mtllib " + mtl_filename + "\n";
    }
    buf += "o ObserveMesh\n";
    if (!mtl_filename.empty()) {
        buf += "usemtl ObservePhotogrammetryMat\n";
    }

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
    if (has_uvs) {
        for (std::size_t i = 0; i < nv; ++i) {
            const glm::vec2& uv = mesh.uvs[i];
            // Wavefront OBJ uses bottom-left V=0; PNG atlas uses top-left V=0 -> flip V = 1 - uv.y
            const int len = std::snprintf(line, sizeof(line), "vt %.6f %.6f\n", uv.x, 1.0f - uv.y);
            if (len > 0) buf.append(line, static_cast<std::size_t>(len));
            if (buf.size() >= 4 * 1024 * 1024) {
                ofs.write(buf.data(), static_cast<std::streamsize>(buf.size()));
                buf.clear();
            }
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
        if (has_uvs && has_normals) {
            len = std::snprintf(line, sizeof(line), "f %u/%u/%u %u/%u/%u %u/%u/%u\n",
                                i0, i0, i0, i1, i1, i1, i2, i2, i2);
        } else if (has_uvs) {
            len = std::snprintf(line, sizeof(line), "f %u/%u %u/%u %u/%u\n", i0, i0, i1, i1, i2, i2);
        } else if (has_normals) {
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
