#include "observe/core/serialization.hpp"
#include "observe/core/path_utf8.hpp"

#include <rapidjson/document.h>
#include <rapidjson/error/en.h>
#include <rapidjson/prettywriter.h>
#include <rapidjson/stringbuffer.h>

#include <cmath>
#include <fstream>
#include <sstream>

namespace observe::core {

namespace {

using Writer = rapidjson::PrettyWriter<rapidjson::StringBuffer>;

void write_str(Writer& w, std::string_view sv) {
    w.String(sv.data(), static_cast<rapidjson::SizeType>(sv.size()));
}

void write_vec3(Writer& w, const glm::dvec3& v) {
    w.StartArray();
    w.Double(v.x);
    w.Double(v.y);
    w.Double(v.z);
    w.EndArray();
}

void write_vec3f(Writer& w, const glm::vec3& v) {
    w.StartArray();
    w.Double(static_cast<double>(v.x));
    w.Double(static_cast<double>(v.y));
    w.Double(static_cast<double>(v.z));
    w.EndArray();
}

void write_quat(Writer& w, const glm::dquat& q) {
    w.StartArray();
    w.Double(q.w);
    w.Double(q.x);
    w.Double(q.y);
    w.Double(q.z);
    w.EndArray();
}

void write_transform(Writer& w, const Transform3D& t) {
    w.StartObject();
    w.Key("position"); write_vec3(w, t.position);
    w.Key("rotation"); write_quat(w, t.rotation);
    w.Key("scale"); write_vec3(w, t.scale);
    w.EndObject();
}

void write_pose(Writer& w, const CameraPose& p) {
    w.StartObject();
    w.Key("position"); write_vec3(w, p.position);
    w.Key("orientation"); write_quat(w, p.orientation);
    w.Key("provenance"); write_str(w, to_string(p.provenance));
    w.Key("confidence"); w.Double(p.confidence);
    w.Key("position_sigma_m"); w.Double(p.position_sigma_m);
    w.Key("rotation_sigma_deg"); w.Double(p.rotation_sigma_deg);
    w.Key("reprojection_error_px"); w.Double(p.reprojection_error_px);
    w.EndObject();
}

void write_policy(Writer& w, const SemanticClassPolicy& p) {
    w.StartObject();
    w.Key("sfm_intra_group"); write_str(w, to_string(p.sfm_intra_group));
    w.Key("sfm_inter_group"); write_str(w, to_string(p.sfm_inter_group));
    w.Key("sfm_weight"); w.Double(p.sfm_weight);
    w.Key("include_in_mesh"); w.Bool(p.include_in_mesh);
    w.Key("separate_mesh_layer"); w.Bool(p.separate_mesh_layer);
    w.Key("include_in_texture"); w.Bool(p.include_in_texture);
    w.Key("environment_role"); write_str(w, to_string(p.environment_role));
    w.Key("requires_prior_gating"); w.Bool(p.requires_prior_gating);
    w.Key("supports_instance_id"); w.Bool(p.supports_instance_id);
    w.Key("isolate_submesh_by_id"); w.Bool(p.isolate_submesh_by_id);
    w.Key("compensate_reflections"); w.Bool(p.compensate_reflections);
    w.EndObject();
}

glm::dvec3 read_vec3(const rapidjson::Value& obj, const char* key, const glm::dvec3& def) {
    if (!obj.IsObject() || !obj.HasMember(key) || !obj[key].IsArray() || obj[key].Size() != 3) {
        return def;
    }
    const auto& a = obj[key];
    if (!a[0].IsNumber() || !a[1].IsNumber() || !a[2].IsNumber()) {
        return def;
    }
    const glm::dvec3 v{a[0].GetDouble(), a[1].GetDouble(), a[2].GetDouble()};
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
        return def;
    }
    return v;
}

glm::vec3 read_vec3f(const rapidjson::Value& obj, const char* key, const glm::vec3& def) {
    const auto d = read_vec3(obj, key, glm::dvec3(def));
    return {static_cast<float>(d.x), static_cast<float>(d.y), static_cast<float>(d.z)};
}

glm::dquat read_quat(const rapidjson::Value& obj, const char* key, const glm::dquat& def) {
    if (!obj.IsObject() || !obj.HasMember(key) || !obj[key].IsArray() || obj[key].Size() != 4) {
        return def;
    }
    const auto& a = obj[key];
    if (!a[0].IsNumber() || !a[1].IsNumber() || !a[2].IsNumber() || !a[3].IsNumber()) {
        return def;
    }
    const glm::dquat q(a[0].GetDouble(), a[1].GetDouble(), a[2].GetDouble(), a[3].GetDouble());
    if (!std::isfinite(q.w) || !std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z)) {
        return def;
    }
    const double n2 = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
    if (n2 < 1e-12) {
        return def;
    }
    return glm::normalize(q);
}

std::string read_str(const rapidjson::Value& obj, const char* key, const std::string& def = "") {
    if (obj.IsObject() && obj.HasMember(key) && obj[key].IsString()) {
        return obj[key].GetString();
    }
    return def;
}

double read_double(const rapidjson::Value& obj, const char* key, double def = 0.0) {
    if (obj.IsObject() && obj.HasMember(key) && obj[key].IsNumber()) {
        return obj[key].GetDouble();
    }
    return def;
}

int read_int(const rapidjson::Value& obj, const char* key, int def = 0) {
    if (obj.IsObject() && obj.HasMember(key) && obj[key].IsInt()) {
        return obj[key].GetInt();
    }
    return def;
}

bool read_bool(const rapidjson::Value& obj, const char* key, bool def = false) {
    if (obj.IsObject() && obj.HasMember(key) && obj[key].IsBool()) {
        return obj[key].GetBool();
    }
    return def;
}

Transform3D read_transform(const rapidjson::Value& v) {
    Transform3D t;
    if (!v.IsObject()) return t;
    t.position = read_vec3(v, "position", {0.0, 0.0, 0.0});
    t.rotation = read_quat(v, "rotation", {1.0, 0.0, 0.0, 0.0});
    t.scale = read_vec3(v, "scale", {1.0, 1.0, 1.0});
    return t;
}

CameraPose read_pose(const rapidjson::Value& v) {
    CameraPose p;
    if (!v.IsObject()) return p;
    p.position = read_vec3(v, "position", {0.0, 0.0, 0.0});
    p.orientation = read_quat(v, "orientation", {1.0, 0.0, 0.0, 0.0});
    if (auto prov = provenance_from_string(read_str(v, "provenance", "Manual"))) {
        p.provenance = *prov;
    }
    p.confidence = read_double(v, "confidence", 1.0);
    p.position_sigma_m = read_double(v, "position_sigma_m", 0.5);
    p.rotation_sigma_deg = read_double(v, "rotation_sigma_deg", 10.0);
    p.reprojection_error_px = read_double(v, "reprojection_error_px", 0.0);
    return p;
}

SemanticClassPolicy read_policy(const rapidjson::Value& v) {
    SemanticClassPolicy p;
    if (!v.IsObject()) return p;
    if (auto u = sfm_usage_from_string(read_str(v, "sfm_intra_group", "Full"))) p.sfm_intra_group = *u;
    if (auto u = sfm_usage_from_string(read_str(v, "sfm_inter_group", "Full"))) p.sfm_inter_group = *u;
    p.sfm_weight = read_double(v, "sfm_weight", 1.0);
    p.include_in_mesh = read_bool(v, "include_in_mesh", true);
    p.separate_mesh_layer = read_bool(v, "separate_mesh_layer", false);
    p.include_in_texture = read_bool(v, "include_in_texture", true);
    if (auto r = environment_role_from_string(read_str(v, "environment_role", "None"))) p.environment_role = *r;
    p.requires_prior_gating = read_bool(v, "requires_prior_gating", false);
    p.supports_instance_id = read_bool(v, "supports_instance_id", false);
    p.isolate_submesh_by_id = read_bool(v, "isolate_submesh_by_id", false);
    p.compensate_reflections = read_bool(v, "compensate_reflections", false);
    return p;
}

} // namespace

std::string serialize_project_to_json(const Project& project) {
    rapidjson::StringBuffer buffer;
    Writer w(buffer);
    w.SetIndent(' ', 2);

    w.StartObject();
    w.Key("schema_version"); write_str(w, project.schema_version);
    w.Key("id"); write_str(w, project.id);
    w.Key("name"); write_str(w, project.name);
    w.Key("root_directory"); write_str(w, project.root_directory);
    w.Key("default_unassigned_class"); write_str(w, to_string(project.default_unassigned_class));

    // Semantic Policy Matrix
    w.Key("policy_matrix");
    w.StartObject();
    for (std::size_t i = 0; i < kSemanticClassCount; ++i) {
        const auto cls = static_cast<SemanticClass>(i);
        const auto name = to_string(cls);
        w.Key(name.data(), static_cast<rapidjson::SizeType>(name.size()));
        write_policy(w, project.policy_matrix.policy_for(cls));
    }
    w.EndObject();

    // Camera profiles catalog (heterogeneous cameras/lenses - Rule R-10)
    w.Key("camera_profiles");
    w.StartArray();
    for (const auto& cp : project.camera_profiles) {
        w.StartObject();
        w.Key("id"); write_str(w, cp.id);
        w.Key("make_model"); write_str(w, cp.make_model);
        w.Key("focal_mm"); w.Double(cp.focal_mm);
        w.Key("sensor_width_mm"); w.Double(cp.sensor_width_mm);
        w.Key("ref_width"); w.Int(cp.ref_width);
        w.Key("ref_height"); w.Int(cp.ref_height);
        w.Key("shared_calibration"); w.Bool(cp.shared_calibration);
        w.Key("intrinsics");
        w.StartObject();
        w.Key("focal_length_px"); w.Double(cp.intrinsics.focal_length_px);
        w.Key("cx"); w.Double(cp.intrinsics.cx);
        w.Key("cy"); w.Double(cp.intrinsics.cy);
        w.Key("fov_y_deg"); w.Double(cp.intrinsics.fov_y_deg);
        w.Key("k1"); w.Double(cp.intrinsics.k1);
        w.Key("k2"); w.Double(cp.intrinsics.k2);
        w.Key("p1"); w.Double(cp.intrinsics.p1);
        w.Key("p2"); w.Double(cp.intrinsics.p2);
        w.EndObject();
        w.EndObject();
    }
    w.EndArray();

    // Instances catalog
    w.Key("instances");
    w.StartArray();
    for (const auto& inst : project.instances) {
        w.StartObject();
        w.Key("id"); write_str(w, inst.id);
        w.Key("label"); write_str(w, inst.label);
        w.Key("semantic_class"); write_str(w, to_string(inst.semantic_class));
        w.Key("color"); write_vec3f(w, inst.color);
        w.Key("notes"); write_str(w, inst.notes);
        w.EndObject();
    }
    w.EndArray();

    // Manual 2D-2D / 3D Control Points (Tie Points, Observe 1.1)
    if (!project.control_points.empty()) {
        w.Key("control_points");
        w.StartArray();
        for (const auto& cp : project.control_points) {
            w.StartObject();
            w.Key("id"); write_str(w, cp.id);
            w.Key("name"); write_str(w, cp.name);
            w.Key("color"); write_vec3f(w, cp.color);
            w.Key("provenance"); write_str(w, to_string(cp.provenance));
            if (cp.world_position.has_value()) {
                w.Key("world_position"); write_vec3(w, *cp.world_position);
            }
            w.Key("observations");
            w.StartArray();
            for (const auto& obs : cp.observations) {
                w.StartObject();
                w.Key("photo_id"); write_str(w, obs.photo_id);
                w.Key("uv");
                w.StartArray(); w.Double(obs.uv.x); w.Double(obs.uv.y); w.EndArray();
                w.Key("weight"); w.Double(obs.weight);
                w.EndObject();
            }
            w.EndArray();
            w.EndObject();
        }
        w.EndArray();
    }

    if (!project.distance_constraints.empty()) {
        w.Key("distance_constraints");
        w.StartArray();
        for (const auto& dc : project.distance_constraints) {
            w.StartObject();
            w.Key("id"); write_str(w, dc.id);
            w.Key("cp_a_id"); write_str(w, dc.cp_a_id);
            w.Key("cp_b_id"); write_str(w, dc.cp_b_id);
            w.Key("distance_m"); w.Double(dc.distance_m);
            w.EndObject();
        }
        w.EndArray();
    }

    // Photos
    w.Key("photos");
    w.StartArray();
    for (const auto& photo : project.photos) {
        w.StartObject();
        w.Key("id"); write_str(w, photo.id);
        w.Key("name"); write_str(w, photo.name);
        w.Key("file_path"); write_str(w, photo.file_path);
        w.Key("width"); w.Int(photo.width);
        w.Key("height"); w.Int(photo.height);
        w.Key("capture_session_id"); write_str(w, photo.capture_session_id);
        w.Key("camera_profile_id"); write_str(w, photo.camera_profile_id);
        w.Key("additive_mode"); write_str(w, to_string(photo.additive_mode));
        w.Key("integrated_in_model"); w.Bool(photo.integrated_in_model);
        w.Key("sharpness_score"); w.Double(photo.sharpness_score);
        w.Key("excluded_blurry"); w.Bool(photo.excluded_blurry);
        w.Key("class_mask_file_path"); write_str(w, photo.class_mask_file_path);
        w.Key("mask_review_state"); write_str(w, to_string(photo.mask_review_state));
        w.Key("mask_class_bitmask"); w.Uint(photo.mask_class_bitmask);
        w.Key("mask_instance_ids");
        w.StartArray();
        for (const auto& mid : photo.mask_instance_ids) {
            write_str(w, mid);
        }
        w.EndArray();

        w.Key("intrinsics");
        w.StartObject();
        w.Key("focal_length_px"); w.Double(photo.intrinsics.focal_length_px);
        w.Key("cx"); w.Double(photo.intrinsics.cx);
        w.Key("cy"); w.Double(photo.intrinsics.cy);
        w.Key("fov_y_deg"); w.Double(photo.intrinsics.fov_y_deg);
        w.Key("k1"); w.Double(photo.intrinsics.k1);
        w.Key("k2"); w.Double(photo.intrinsics.k2);
        w.Key("p1"); w.Double(photo.intrinsics.p1);
        w.Key("p2"); w.Double(photo.intrinsics.p2);
        w.EndObject();

        if (photo.prior_pose.has_value()) {
            w.Key("prior_pose");
            write_pose(w, *photo.prior_pose);
        }
        if (photo.computed_pose.has_value()) {
            w.Key("computed_pose");
            write_pose(w, *photo.computed_pose);
        }

        w.Key("regions");
        w.StartArray();
        for (const auto& reg : photo.regions) {
            w.StartObject();
            w.Key("id"); write_str(w, reg.id);
            w.Key("semantic_class"); write_str(w, to_string(reg.semantic_class));
            w.Key("instance_id"); write_str(w, reg.instance_id);
            w.Key("mask_file_path"); write_str(w, reg.mask_file_path);
            w.Key("provenance"); write_str(w, to_string(reg.provenance));
            w.Key("confidence"); w.Double(reg.confidence);
            w.Key("polygon_uv");
            w.StartArray();
            for (const auto& uv : reg.polygon_uv) {
                w.StartArray();
                w.Double(static_cast<double>(uv.x));
                w.Double(static_cast<double>(uv.y));
                w.EndArray();
            }
            w.EndArray();
            w.EndObject();
        }
        w.EndArray();

        w.Key("structural_constraints");
        w.StartArray();
        for (const auto& sc : photo.structural_constraints) {
            w.StartObject();
            w.Key("id"); write_str(w, sc.id);
            w.Key("kind"); write_str(w, to_string(sc.kind));
            w.Key("label"); write_str(w, sc.label);
            w.Key("known_length_m"); w.Double(sc.known_length_m);
            w.Key("smoothness_strength"); w.Double(static_cast<double>(sc.smoothness_strength));
            w.Key("enforce_zero_roughness"); w.Bool(sc.enforce_zero_roughness);
            w.Key("provenance"); write_str(w, to_string(sc.provenance));
            w.Key("confidence"); w.Double(sc.confidence);
            w.Key("points_uv");
            w.StartArray();
            for (const auto& pt : sc.points_uv) {
                w.StartArray();
                w.Double(static_cast<double>(pt.x));
                w.Double(static_cast<double>(pt.y));
                w.EndArray();
            }
            w.EndArray();
            w.EndObject();
        }
        w.EndArray();

        w.EndObject();
    }
    w.EndArray();

    // Groups
    w.Key("groups");
    w.StartArray();
    for (const auto& g : project.groups) {
        w.StartObject();
        w.Key("id"); write_str(w, g.id);
        w.Key("name"); write_str(w, g.name);
        w.Key("folder_path"); write_str(w, g.folder_path);
        w.Key("kind"); write_str(w, to_string(g.kind));
        w.Key("visible"); w.Bool(g.visible);
        w.Key("accent_color"); write_vec3f(w, g.accent_color);
        w.Key("dirty"); w.Bool(g.dirty);

        w.Key("photo_ids");
        w.StartArray();
        for (const auto& pid : g.photo_ids) {
            write_str(w, pid);
        }
        w.EndArray();

        w.Key("policy_overrides");
        w.StartObject();
        for (const auto& [cls, pol] : g.policy_overrides) {
            const auto name = to_string(cls);
            w.Key(name.data(), static_cast<rapidjson::SizeType>(name.size()));
            write_policy(w, pol);
        }
        w.EndObject();
        if (g.default_unassigned_class_override.has_value()) {
            w.Key("default_unassigned_class_override");
            write_str(w, to_string(*g.default_unassigned_class_override));
        }

        // Environment
        w.Key("environment");
        w.StartObject();
        w.Key("scale_preset"); write_str(w, to_string(g.environment.scale_preset));
        w.Key("chunk_size_m"); w.Double(g.environment.chunk_size_m);
        w.Key("chunks");
        w.StartArray();
        for (const auto& ch : g.environment.chunks) {
            w.StartObject();
            w.Key("id"); write_str(w, ch.id);
            w.Key("grid_coord");
            w.StartArray();
            w.Int(ch.grid_coord.x); w.Int(ch.grid_coord.y); w.Int(ch.grid_coord.z);
            w.EndArray();
            w.Key("bbox_min"); write_vec3(w, ch.bbox_min);
            w.Key("bbox_max"); write_vec3(w, ch.bbox_max);
            w.Key("voxel_size_m"); w.Double(ch.voxel_size_m);
            w.Key("state"); write_str(w, to_string(ch.state));
            w.Key("coverage_confidence"); w.Double(static_cast<double>(ch.coverage_confidence));
            w.Key("contributing_photo_ids");
            w.StartArray();
            for (const auto& pid : ch.contributing_photo_ids) write_str(w, pid);
            w.EndArray();
            w.EndObject();
        }
        w.EndArray();
        w.Key("has_ground_plane"); w.Bool(g.environment.has_ground_plane);
        w.Key("ground_plane_normal"); write_vec3(w, g.environment.ground_plane_normal);
        w.Key("ground_plane_height"); w.Double(g.environment.ground_plane_height);
        w.Key("sky_zenith_color"); write_vec3f(w, g.environment.sky_zenith_color);
        w.Key("sky_horizon_color"); write_vec3f(w, g.environment.sky_horizon_color);
        w.Key("sky_env_map_path"); write_str(w, g.environment.sky_env_map_path);
        w.Key("points");
        w.SetFormatOptions(rapidjson::kFormatSingleLineArray);
        w.SetMaxDecimalPlaces(6);
        w.StartArray();
        for (const auto& pt : g.environment.points) {
            w.StartObject();
            w.Key("position"); write_vec3(w, pt.position);
            w.Key("color"); write_vec3f(w, pt.color);
            if (pt.has_normal) {
                w.Key("normal"); write_vec3f(w, pt.normal);
            }
            w.Key("semantic_class"); write_str(w, to_string(pt.semantic_class));
            if (!pt.instance_id.empty()) {
                w.Key("instance_id"); write_str(w, pt.instance_id);
            }
            if (!pt.island_id.empty()) {
                w.Key("island_id"); write_str(w, pt.island_id);
            }
            w.Key("confidence"); w.Double(static_cast<double>(pt.confidence));
            w.EndObject();
        }
        w.EndArray();
        w.SetMaxDecimalPlaces(Writer::kDefaultMaxDecimalPlaces);
        w.SetFormatOptions(rapidjson::kFormatDefault);
        w.Key("islands");
        w.StartArray();
        for (const auto& isl : g.environment.islands) {
            w.StartObject();
            w.Key("id"); write_str(w, isl.id);
            w.Key("name"); write_str(w, isl.name);
            w.Key("accent_color"); write_vec3f(w, isl.accent_color);
            w.Key("photo_ids");
            w.StartArray();
            for (const auto& pid : isl.photo_ids) write_str(w, pid);
            w.EndArray();
            w.Key("bbox_min"); write_vec3(w, isl.bbox_min);
            w.Key("bbox_max"); write_vec3(w, isl.bbox_max);
            w.Key("point_count"); w.Uint64(static_cast<std::uint64_t>(isl.point_count));
            w.Key("mean_reprojection_error_px"); w.Double(isl.mean_reprojection_error_px);
            w.Key("visible"); w.Bool(isl.visible);
            w.EndObject();
        }
        w.EndArray();
        w.Key("guide_objects");
        w.StartArray();
        for (const auto& gd : g.environment.guide_objects) {
            w.StartObject();
            w.Key("id"); write_str(w, gd.id);
            w.Key("name"); write_str(w, gd.name);
            w.Key("instance_id"); write_str(w, gd.instance_id);
            w.Key("shape"); write_str(w, to_string(gd.shape));
            w.Key("transform"); write_transform(w, gd.transform);
            w.Key("color"); write_vec3f(w, gd.color);
            w.Key("exact_metric_scale"); w.Bool(gd.exact_metric_scale);
            w.Key("tolerance_m"); w.Double(gd.tolerance_m);
            w.Key("provenance"); write_str(w, to_string(gd.provenance));
            w.Key("visible"); w.Bool(gd.visible);
            w.EndObject();
        }
        w.EndArray();
        w.EndObject();

        // Models
        w.Key("models");
        w.StartArray();
        for (const auto& m : g.models) {
            w.StartObject();
            w.Key("id"); write_str(w, m.id);
            w.Key("name"); write_str(w, m.name);
            w.Key("layer"); write_str(w, to_string(m.layer));
            w.Key("instance_id"); write_str(w, m.instance_id);
            w.Key("mesh_file_path"); write_str(w, m.mesh_file_path);
            w.SetFormatOptions(rapidjson::kFormatSingleLineArray);
            w.SetMaxDecimalPlaces(6);
            w.Key("preview_vertices");
            w.StartArray();
            for (const auto& v : m.preview.vertices) {
                write_vec3f(w, v);
            }
            w.EndArray();
            if (!m.preview.colors.empty() && m.preview.colors.size() == m.preview.vertices.size()) {
                w.Key("preview_colors");
                w.StartArray();
                for (const auto& c : m.preview.colors) {
                    write_vec3f(w, c);
                }
                w.EndArray();
            }
            if (!m.preview.uvs.empty() && m.preview.uvs.size() == m.preview.vertices.size()) {
                w.Key("preview_uvs");
                w.StartArray();
                for (const auto& uv : m.preview.uvs) {
                    w.StartArray();
                    w.Double(uv.x);
                    w.Double(uv.y);
                    w.EndArray();
                }
                w.EndArray();
            }
            if (!m.preview.texture_path.empty()) {
                w.Key("preview_texture_path");
                write_str(w, m.preview.texture_path);
            }
            if (!m.preview.normal_texture_path.empty()) {
                w.Key("preview_normal_texture_path");
                write_str(w, m.preview.normal_texture_path);
            }
            w.Key("preview_indices");
            w.StartArray();
            for (const auto idx : m.preview.indices) {
                w.Uint(idx);
            }
            w.EndArray();
            w.SetMaxDecimalPlaces(Writer::kDefaultMaxDecimalPlaces);
            w.SetFormatOptions(rapidjson::kFormatDefault);
            w.EndObject();
        }
        w.EndArray();

        // Textures
        w.Key("textures");
        w.StartArray();
        for (const auto& tx : g.textures) {
            w.StartObject();
            w.Key("id"); write_str(w, tx.id);
            w.Key("name"); write_str(w, tx.name);
            w.Key("albedo_path"); write_str(w, tx.albedo_path);
            w.Key("normal_path"); write_str(w, tx.normal_path);
            w.Key("roughness_path"); write_str(w, tx.roughness_path);
            w.EndObject();
        }
        w.EndArray();

        // Merged children
        w.Key("merged_children");
        w.StartArray();
        for (const auto& ch : g.merged_children) {
            w.StartObject();
            w.Key("child_group_id"); write_str(w, ch.child_group_id);
            w.Key("transform"); write_transform(w, ch.transform);
            w.Key("locked"); w.Bool(ch.locked);
            w.Key("provenance"); write_str(w, to_string(ch.provenance));
            w.EndObject();
        }
        w.EndArray();

        // Alignment constraints
        w.Key("alignment_constraints");
        w.StartArray();
        for (const auto& c : g.alignment_constraints) {
            w.StartObject();
            w.Key("id"); write_str(w, c.id);
            w.Key("type"); write_str(w, to_string(c.type));
            w.Key("group_a_id"); write_str(w, c.group_a_id);
            w.Key("group_b_id"); write_str(w, c.group_b_id);
            w.Key("shared_instance_id"); write_str(w, c.shared_instance_id);
            w.Key("photo_a_id"); write_str(w, c.photo_a_id);
            w.Key("photo_b_id"); write_str(w, c.photo_b_id);
            w.Key("weight"); w.Double(c.weight);
            w.EndObject();
        }
        w.EndArray();

        w.EndObject();
    }
    w.EndArray();

    w.EndObject();
    return buffer.GetString();
}

std::optional<Project> deserialize_project_from_json(const std::string& json_text, std::string* error_out) {
    rapidjson::Document doc;
    doc.Parse(json_text.c_str());
    if (doc.HasParseError()) {
        if (error_out) {
            *error_out = std::string("JSON parse error: ") + rapidjson::GetParseError_En(doc.GetParseError());
        }
        return std::nullopt;
    }
    if (!doc.IsObject()) {
        if (error_out) {
            *error_out = "JSON root must be an object";
        }
        return std::nullopt;
    }

    Project proj;
    proj.schema_version = read_str(doc, "schema_version", "1.0.0");
    proj.id = read_str(doc, "id", "project-01");
    proj.name = read_str(doc, "name", "Untitled Observe Project");
    proj.root_directory = read_str(doc, "root_directory", "");
    if (auto def_cls = semantic_class_from_string(read_str(doc, "default_unassigned_class", "Static"))) {
        proj.default_unassigned_class = *def_cls;
    }

    if (doc.HasMember("policy_matrix") && doc["policy_matrix"].IsObject()) {
        const auto& pm = doc["policy_matrix"];
        for (auto it = pm.MemberBegin(); it != pm.MemberEnd(); ++it) {
            if (auto cls = semantic_class_from_string(it->name.GetString())) {
                proj.policy_matrix.set_policy(*cls, read_policy(it->value));
            }
        }
    }

    if (doc.HasMember("camera_profiles") && doc["camera_profiles"].IsArray()) {
        for (const auto& cv : doc["camera_profiles"].GetArray()) {
            if (!cv.IsObject()) continue;
            CameraProfile cp;
            cp.id = read_str(cv, "id");
            cp.make_model = read_str(cv, "make_model");
            cp.focal_mm = read_double(cv, "focal_mm", 28.0);
            cp.sensor_width_mm = read_double(cv, "sensor_width_mm", 36.0);
            cp.ref_width = read_int(cv, "ref_width", 0);
            cp.ref_height = read_int(cv, "ref_height", 0);
            cp.shared_calibration = read_bool(cv, "shared_calibration", true);
            if (cv.HasMember("intrinsics") && cv["intrinsics"].IsObject()) {
                const auto& intr = cv["intrinsics"];
                cp.intrinsics.focal_length_px = read_double(intr, "focal_length_px", 1800.0);
                cp.intrinsics.cx = read_double(intr, "cx", 960.0);
                cp.intrinsics.cy = read_double(intr, "cy", 540.0);
                cp.intrinsics.fov_y_deg = read_double(intr, "fov_y_deg", 50.0);
                cp.intrinsics.k1 = read_double(intr, "k1", 0.0);
                cp.intrinsics.k2 = read_double(intr, "k2", 0.0);
                cp.intrinsics.p1 = read_double(intr, "p1", 0.0);
                cp.intrinsics.p2 = read_double(intr, "p2", 0.0);
            }
            proj.camera_profiles.push_back(std::move(cp));
        }
    }

    if (doc.HasMember("instances") && doc["instances"].IsArray()) {
        for (const auto& iv : doc["instances"].GetArray()) {
            if (!iv.IsObject()) continue;
            InstanceDefinition inst;
            inst.id = read_str(iv, "id");
            inst.label = read_str(iv, "label");
            if (auto cls = semantic_class_from_string(read_str(iv, "semantic_class", "Identified"))) {
                inst.semantic_class = *cls;
            }
            inst.color = read_vec3f(iv, "color", default_color_for(inst.semantic_class));
            inst.notes = read_str(iv, "notes");
            proj.instances.push_back(std::move(inst));
        }
    }

    if (doc.HasMember("control_points") && doc["control_points"].IsArray()) {
        for (const auto& cpv : doc["control_points"].GetArray()) {
            if (!cpv.IsObject()) continue;
            ControlPoint cp;
            cp.id = read_str(cpv, "id");
            cp.name = read_str(cpv, "name", cp.id);
            cp.color = read_vec3f(cpv, "color", {0.96f, 0.28f, 0.78f});
            if (auto prov = provenance_from_string(read_str(cpv, "provenance", "Manual"))) {
                cp.provenance = *prov;
            }
            if (cpv.HasMember("world_position") && cpv["world_position"].IsArray() && cpv["world_position"].Size() == 3) {
                cp.world_position = read_vec3(cpv, "world_position", {0.0, 0.0, 0.0});
            }
            if (cpv.HasMember("observations") && cpv["observations"].IsArray()) {
                for (const auto& ov : cpv["observations"].GetArray()) {
                    if (!ov.IsObject()) continue;
                    TiePointObservation obs;
                    obs.photo_id = read_str(ov, "photo_id");
                    obs.weight = read_double(ov, "weight", 4.0);
                    if (ov.HasMember("uv") && ov["uv"].IsArray() && ov["uv"].Size() == 2 &&
                        ov["uv"][0].IsNumber() && ov["uv"][1].IsNumber()) {
                        const float ux = static_cast<float>(ov["uv"][0].GetDouble());
                        const float uy = static_cast<float>(ov["uv"][1].GetDouble());
                        if (std::isfinite(ux) && std::isfinite(uy)) {
                            obs.uv = {ux, uy};
                        }
                    }
                    if (!obs.photo_id.empty()) cp.observations.push_back(std::move(obs));
                }
            }
            if (!cp.id.empty()) proj.control_points.push_back(std::move(cp));
        }
    }

    if (doc.HasMember("distance_constraints") && doc["distance_constraints"].IsArray()) {
        for (const auto& dcv : doc["distance_constraints"].GetArray()) {
            if (!dcv.IsObject()) continue;
            TiePointDistanceConstraint dc;
            dc.id = read_str(dcv, "id");
            dc.cp_a_id = read_str(dcv, "cp_a_id");
            dc.cp_b_id = read_str(dcv, "cp_b_id");
            dc.distance_m = read_double(dcv, "distance_m", 1.0);
            if (!dc.cp_a_id.empty() && !dc.cp_b_id.empty() && dc.distance_m > 0.0) {
                proj.distance_constraints.push_back(std::move(dc));
            }
        }
    }

    if (doc.HasMember("photos") && doc["photos"].IsArray()) {
        for (const auto& pv : doc["photos"].GetArray()) {
            if (!pv.IsObject()) continue;
            Photo photo;
            photo.id = read_str(pv, "id");
            photo.name = read_str(pv, "name");
            photo.file_path = read_str(pv, "file_path");
            photo.width = read_int(pv, "width", 1920);
            photo.height = read_int(pv, "height", 1080);
            photo.capture_session_id = read_str(pv, "capture_session_id", "default-session");
            photo.camera_profile_id = read_str(pv, "camera_profile_id", "");
            if (auto am = additive_mode_from_string(read_str(pv, "additive_mode", "FillAndRefine"))) {
                photo.additive_mode = *am;
            }
            photo.integrated_in_model = read_bool(pv, "integrated_in_model", false);
            photo.sharpness_score = read_double(pv, "sharpness_score", -1.0);
            photo.excluded_blurry = read_bool(pv, "excluded_blurry", false);
            photo.class_mask_file_path = read_str(pv, "class_mask_file_path", "");
            if (auto mrs = mask_review_state_from_string(read_str(pv, "mask_review_state", "Untouched"))) {
                photo.mask_review_state = *mrs;
            }
            if (pv.HasMember("mask_class_bitmask") && pv["mask_class_bitmask"].IsUint()) {
                photo.mask_class_bitmask = static_cast<std::uint16_t>(pv["mask_class_bitmask"].GetUint());
            }
            if (pv.HasMember("mask_instance_ids") && pv["mask_instance_ids"].IsArray()) {
                for (const auto& mv : pv["mask_instance_ids"].GetArray()) {
                    if (mv.IsString()) photo.mask_instance_ids.push_back(mv.GetString());
                }
            }

            if (pv.HasMember("intrinsics") && pv["intrinsics"].IsObject()) {
                const auto& intr = pv["intrinsics"];
                photo.intrinsics.focal_length_px = read_double(intr, "focal_length_px", 1800.0);
                photo.intrinsics.cx = read_double(intr, "cx", 960.0);
                photo.intrinsics.cy = read_double(intr, "cy", 540.0);
                photo.intrinsics.fov_y_deg = read_double(intr, "fov_y_deg", 50.0);
                photo.intrinsics.k1 = read_double(intr, "k1", 0.0);
                photo.intrinsics.k2 = read_double(intr, "k2", 0.0);
                photo.intrinsics.p1 = read_double(intr, "p1", 0.0);
                photo.intrinsics.p2 = read_double(intr, "p2", 0.0);
            }

            if (pv.HasMember("prior_pose") && pv["prior_pose"].IsObject()) {
                photo.prior_pose = read_pose(pv["prior_pose"]);
            }
            if (pv.HasMember("computed_pose") && pv["computed_pose"].IsObject()) {
                photo.computed_pose = read_pose(pv["computed_pose"]);
            }

            if (pv.HasMember("regions") && pv["regions"].IsArray()) {
                for (const auto& rv : pv["regions"].GetArray()) {
                    if (!rv.IsObject()) continue;
                    SemanticRegion reg;
                    reg.id = read_str(rv, "id");
                    if (auto cls = semantic_class_from_string(read_str(rv, "semantic_class", "Static"))) {
                        reg.semantic_class = *cls;
                    }
                    reg.instance_id = read_str(rv, "instance_id");
                    reg.mask_file_path = read_str(rv, "mask_file_path");
                    if (auto prov = provenance_from_string(read_str(rv, "provenance", "Manual"))) {
                        reg.provenance = *prov;
                    }
                    reg.confidence = read_double(rv, "confidence", 1.0);
                    if (rv.HasMember("polygon_uv") && rv["polygon_uv"].IsArray()) {
                        for (const auto& uv : rv["polygon_uv"].GetArray()) {
                            if (uv.IsArray() && uv.Size() == 2 && uv[0].IsNumber() && uv[1].IsNumber()) {
                                const float ux = static_cast<float>(uv[0].GetDouble());
                                const float uy = static_cast<float>(uv[1].GetDouble());
                                if (std::isfinite(ux) && std::isfinite(uy)) {
                                    reg.polygon_uv.emplace_back(ux, uy);
                                }
                            }
                        }
                    }
                    photo.regions.push_back(std::move(reg));
                }
            }

            if (pv.HasMember("structural_constraints") && pv["structural_constraints"].IsArray()) {
                for (const auto& sv : pv["structural_constraints"].GetArray()) {
                    if (!sv.IsObject()) continue;
                    StructuralConstraint sc;
                    sc.id = read_str(sv, "id");
                    if (auto k = structural_constraint_kind_from_string(read_str(sv, "kind", "VerticalLine"))) {
                        sc.kind = *k;
                    }
                    sc.label = read_str(sv, "label");
                    sc.known_length_m = read_double(sv, "known_length_m", 0.0);
                    sc.smoothness_strength = static_cast<float>(read_double(sv, "smoothness_strength", 1.0));
                    sc.enforce_zero_roughness = read_bool(sv, "enforce_zero_roughness", true);
                    if (auto prov = provenance_from_string(read_str(sv, "provenance", "Manual"))) {
                        sc.provenance = *prov;
                    }
                    sc.confidence = read_double(sv, "confidence", 1.0);
                    if (sv.HasMember("points_uv") && sv["points_uv"].IsArray()) {
                        for (const auto& uv : sv["points_uv"].GetArray()) {
                            if (uv.IsArray() && uv.Size() == 2 && uv[0].IsNumber() && uv[1].IsNumber()) {
                                const float ux = static_cast<float>(uv[0].GetDouble());
                                const float uy = static_cast<float>(uv[1].GetDouble());
                                if (std::isfinite(ux) && std::isfinite(uy)) {
                                    sc.points_uv.emplace_back(ux, uy);
                                }
                            }
                        }
                    }
                    photo.structural_constraints.push_back(std::move(sc));
                }
            }

            proj.photos.push_back(std::move(photo));
        }
    }

    if (doc.HasMember("groups") && doc["groups"].IsArray()) {
        for (const auto& gv : doc["groups"].GetArray()) {
            if (!gv.IsObject()) continue;
            Group g;
            g.id = read_str(gv, "id");
            g.name = read_str(gv, "name");
            g.folder_path = read_str(gv, "folder_path");
            if (auto k = group_kind_from_string(read_str(gv, "kind", "Atomic"))) {
                g.kind = *k;
            }
            g.visible = read_bool(gv, "visible", true);
            g.accent_color = read_vec3f(gv, "accent_color", {0.35f, 0.72f, 0.95f});
            g.dirty = read_bool(gv, "dirty", false);

            if (gv.HasMember("photo_ids") && gv["photo_ids"].IsArray()) {
                for (const auto& pid : gv["photo_ids"].GetArray()) {
                    if (pid.IsString()) g.photo_ids.push_back(pid.GetString());
                }
            }

            if (gv.HasMember("policy_overrides") && gv["policy_overrides"].IsObject()) {
                const auto& po = gv["policy_overrides"];
                for (auto it = po.MemberBegin(); it != po.MemberEnd(); ++it) {
                    if (auto cls = semantic_class_from_string(it->name.GetString())) {
                        g.policy_overrides[*cls] = read_policy(it->value);
                    }
                }
            }
            if (gv.HasMember("default_unassigned_class_override") && gv["default_unassigned_class_override"].IsString()) {
                if (auto cls = semantic_class_from_string(gv["default_unassigned_class_override"].GetString())) {
                    g.default_unassigned_class_override = *cls;
                }
            }

            if (gv.HasMember("environment") && gv["environment"].IsObject()) {
                const auto& env = gv["environment"];
                if (auto sp = scale_preset_from_string(read_str(env, "scale_preset", "RoomOrBuilding"))) {
                    g.environment.scale_preset = *sp;
                }
                g.environment.chunk_size_m = read_double(env, "chunk_size_m", default_chunk_size_m(g.environment.scale_preset));
                if (env.HasMember("chunks") && env["chunks"].IsArray()) {
                    for (const auto& chv : env["chunks"].GetArray()) {
                        if (!chv.IsObject()) continue;
                        SpatialChunk ch;
                        ch.id = read_str(chv, "id");
                        if (chv.HasMember("grid_coord") && chv["grid_coord"].IsArray() && chv["grid_coord"].Size() == 3 &&
                            chv["grid_coord"][0].IsInt() && chv["grid_coord"][1].IsInt() && chv["grid_coord"][2].IsInt()) {
                            ch.grid_coord = {chv["grid_coord"][0].GetInt(), chv["grid_coord"][1].GetInt(), chv["grid_coord"][2].GetInt()};
                        }
                        ch.bbox_min = read_vec3(chv, "bbox_min", {0.0, 0.0, 0.0});
                        ch.bbox_max = read_vec3(chv, "bbox_max", {2.0, 2.0, 2.0});
                        ch.voxel_size_m = read_double(chv, "voxel_size_m", 0.02);
                        if (auto st = chunk_state_from_string(read_str(chv, "state", "Clean"))) {
                            ch.state = *st;
                        }
                        ch.coverage_confidence = static_cast<float>(read_double(chv, "coverage_confidence", 0.0));
                        if (chv.HasMember("contributing_photo_ids") && chv["contributing_photo_ids"].IsArray()) {
                            for (const auto& pid : chv["contributing_photo_ids"].GetArray()) {
                                if (pid.IsString()) ch.contributing_photo_ids.push_back(pid.GetString());
                            }
                        }
                        g.environment.chunks.push_back(std::move(ch));
                    }
                }
                g.environment.has_ground_plane = read_bool(env, "has_ground_plane", true);
                g.environment.ground_plane_normal = read_vec3(env, "ground_plane_normal", {0.0, 1.0, 0.0});
                g.environment.ground_plane_height = read_double(env, "ground_plane_height", 0.0);
                g.environment.sky_zenith_color = read_vec3f(env, "sky_zenith_color", {0.10f, 0.18f, 0.34f});
                g.environment.sky_horizon_color = read_vec3f(env, "sky_horizon_color", {0.25f, 0.36f, 0.50f});
                g.environment.sky_env_map_path = read_str(env, "sky_env_map_path");

                if (env.HasMember("points") && env["points"].IsArray()) {
                    for (const auto& ptv : env["points"].GetArray()) {
                        if (!ptv.IsObject()) continue;
                        EnvironmentPoint pt;
                        pt.position = read_vec3(ptv, "position", {0.0, 0.0, 0.0});
                        pt.color = read_vec3f(ptv, "color", {0.8f, 0.8f, 0.8f});
                        if (ptv.HasMember("normal")) {
                            pt.normal = read_vec3f(ptv, "normal", {0.0f, 1.0f, 0.0f});
                            pt.has_normal = true;
                        }
                        if (auto cls = semantic_class_from_string(read_str(ptv, "semantic_class", "Static"))) {
                            pt.semantic_class = *cls;
                        }
                        pt.instance_id = read_str(ptv, "instance_id");
                        pt.island_id = read_str(ptv, "island_id");
                        pt.confidence = static_cast<float>(read_double(ptv, "confidence", 1.0));
                        g.environment.points.push_back(std::move(pt));
                    }
                }

                if (env.HasMember("islands") && env["islands"].IsArray()) {
                    for (const auto& iv : env["islands"].GetArray()) {
                        if (!iv.IsObject()) continue;
                        SfmIsland isl;
                        isl.id = read_str(iv, "id");
                        isl.name = read_str(iv, "name");
                        isl.accent_color = read_vec3f(iv, "accent_color", {0.24f, 0.82f, 0.45f});
                        if (iv.HasMember("photo_ids") && iv["photo_ids"].IsArray()) {
                            for (const auto& pid : iv["photo_ids"].GetArray()) {
                                if (pid.IsString()) isl.photo_ids.push_back(pid.GetString());
                            }
                        }
                        isl.bbox_min = read_vec3(iv, "bbox_min", {0.0, 0.0, 0.0});
                        isl.bbox_max = read_vec3(iv, "bbox_max", {0.0, 0.0, 0.0});
                        if (iv.HasMember("point_count") && iv["point_count"].IsUint64()) {
                            isl.point_count = static_cast<std::size_t>(iv["point_count"].GetUint64());
                        }
                        isl.mean_reprojection_error_px = read_double(iv, "mean_reprojection_error_px", 0.0);
                        isl.visible = read_bool(iv, "visible", true);
                        g.environment.islands.push_back(std::move(isl));
                    }
                }

                if (env.HasMember("guide_objects") && env["guide_objects"].IsArray()) {
                    for (const auto& gdv : env["guide_objects"].GetArray()) {
                        if (!gdv.IsObject()) continue;
                        ProxyGuideObject gd;
                        gd.id = read_str(gdv, "id");
                        gd.name = read_str(gdv, "name");
                        gd.instance_id = read_str(gdv, "instance_id");
                        if (auto sh = proxy_guide_shape_from_string(read_str(gdv, "shape", "Box"))) {
                            gd.shape = *sh;
                        }
                        if (gdv.HasMember("transform")) {
                            gd.transform = read_transform(gdv["transform"]);
                        }
                        gd.color = read_vec3f(gdv, "color", {0.98f, 0.80f, 0.24f});
                        gd.exact_metric_scale = read_bool(gdv, "exact_metric_scale", false);
                        gd.tolerance_m = read_double(gdv, "tolerance_m", 0.15);
                        if (auto prov = provenance_from_string(read_str(gdv, "provenance", "Manual"))) {
                            gd.provenance = *prov;
                        }
                        gd.visible = read_bool(gdv, "visible", true);
                        g.environment.guide_objects.push_back(std::move(gd));
                    }
                }
            }

            if (gv.HasMember("models") && gv["models"].IsArray()) {
                for (const auto& mv : gv["models"].GetArray()) {
                    if (!mv.IsObject()) continue;
                    ModelAsset m;
                    m.id = read_str(mv, "id");
                    m.name = read_str(mv, "name");
                    if (auto lay = model_layer_from_string(read_str(mv, "layer", "StaticMain"))) {
                        m.layer = *lay;
                    }
                    m.instance_id = read_str(mv, "instance_id");
                    m.mesh_file_path = read_str(mv, "mesh_file_path");
                    if (mv.HasMember("preview_vertices") && mv["preview_vertices"].IsArray()) {
                        for (const auto& vv : mv["preview_vertices"].GetArray()) {
                            if (vv.IsArray() && vv.Size() == 3 && vv[0].IsNumber() && vv[1].IsNumber() && vv[2].IsNumber()) {
                                const float vx = static_cast<float>(vv[0].GetDouble());
                                const float vy = static_cast<float>(vv[1].GetDouble());
                                const float vz = static_cast<float>(vv[2].GetDouble());
                                if (std::isfinite(vx) && std::isfinite(vy) && std::isfinite(vz)) {
                                    m.preview.vertices.emplace_back(vx, vy, vz);
                                }
                            }
                        }
                    }
                    if (mv.HasMember("preview_colors") && mv["preview_colors"].IsArray()) {
                        for (const auto& cv : mv["preview_colors"].GetArray()) {
                            if (cv.IsArray() && cv.Size() == 3 && cv[0].IsNumber() && cv[1].IsNumber() && cv[2].IsNumber()) {
                                const float r = static_cast<float>(cv[0].GetDouble());
                                const float g_c = static_cast<float>(cv[1].GetDouble());
                                const float b = static_cast<float>(cv[2].GetDouble());
                                if (std::isfinite(r) && std::isfinite(g_c) && std::isfinite(b)) {
                                    m.preview.colors.emplace_back(r, g_c, b);
                                }
                            }
                        }
                    }
                    if (mv.HasMember("preview_uvs") && mv["preview_uvs"].IsArray()) {
                        for (const auto& uvv : mv["preview_uvs"].GetArray()) {
                            if (uvv.IsArray() && uvv.Size() == 2 && uvv[0].IsNumber() && uvv[1].IsNumber()) {
                                const float u = static_cast<float>(uvv[0].GetDouble());
                                const float v = static_cast<float>(uvv[1].GetDouble());
                                if (std::isfinite(u) && std::isfinite(v)) {
                                    m.preview.uvs.emplace_back(u, v);
                                }
                            }
                        }
                    }
                    m.preview.texture_path = read_str(mv, "preview_texture_path");
                    m.preview.normal_texture_path = read_str(mv, "preview_normal_texture_path");
                    if (mv.HasMember("preview_indices") && mv["preview_indices"].IsArray()) {
                        for (const auto& iv : mv["preview_indices"].GetArray()) {
                            if (iv.IsUint()) {
                                m.preview.indices.push_back(iv.GetUint());
                            }
                        }
                    }
                    g.models.push_back(std::move(m));
                }
            }

            if (gv.HasMember("textures") && gv["textures"].IsArray()) {
                for (const auto& tv : gv["textures"].GetArray()) {
                    if (!tv.IsObject()) continue;
                    TextureSet tx;
                    tx.id = read_str(tv, "id");
                    tx.name = read_str(tv, "name");
                    tx.albedo_path = read_str(tv, "albedo_path");
                    tx.normal_path = read_str(tv, "normal_path");
                    tx.roughness_path = read_str(tv, "roughness_path");
                    g.textures.push_back(std::move(tx));
                }
            }

            if (gv.HasMember("merged_children") && gv["merged_children"].IsArray()) {
                for (const auto& chv : gv["merged_children"].GetArray()) {
                    if (!chv.IsObject()) continue;
                    MergedGroupChild ch;
                    ch.child_group_id = read_str(chv, "child_group_id");
                    if (chv.HasMember("transform")) {
                        ch.transform = read_transform(chv["transform"]);
                    }
                    ch.locked = read_bool(chv, "locked", false);
                    if (auto prov = provenance_from_string(read_str(chv, "provenance", "Manual"))) {
                        ch.provenance = *prov;
                    }
                    g.merged_children.push_back(std::move(ch));
                }
            }

            if (gv.HasMember("alignment_constraints") && gv["alignment_constraints"].IsArray()) {
                for (const auto& cv : gv["alignment_constraints"].GetArray()) {
                    if (!cv.IsObject()) continue;
                    AlignmentConstraint c;
                    c.id = read_str(cv, "id");
                    if (auto t = alignment_constraint_type_from_string(read_str(cv, "type", "ManualTransform"))) {
                        c.type = *t;
                    }
                    c.group_a_id = read_str(cv, "group_a_id");
                    c.group_b_id = read_str(cv, "group_b_id");
                    c.shared_instance_id = read_str(cv, "shared_instance_id");
                    c.photo_a_id = read_str(cv, "photo_a_id");
                    c.photo_b_id = read_str(cv, "photo_b_id");
                    c.weight = read_double(cv, "weight", 1.0);
                    g.alignment_constraints.push_back(std::move(c));
                }
            }

            proj.groups.push_back(std::move(g));
        }
    }

    return proj;
}

bool save_project_file(const Project& project,
                       const std::filesystem::path& file_path,
                       std::string* error_out) {
    const std::string json = serialize_project_to_json(project);
    std::error_code ec;
    if (file_path.has_parent_path()) {
        std::filesystem::create_directories(file_path.parent_path(), ec);
    }

    // Atomic save: write to sibling .tmp then replace target so crashes never corrupt .observe.json
    std::filesystem::path tmp_path = file_path;
    tmp_path += ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            if (error_out) *error_out = "Unable to open temp file for writing: " + path_to_utf8(tmp_path);
            return false;
        }
        ofs.write(json.data(), static_cast<std::streamsize>(json.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(tmp_path, ec);
            if (error_out) *error_out = "Write failed for file: " + path_to_utf8(file_path);
            return false;
        }
    }

    ec.clear();
    std::filesystem::rename(tmp_path, file_path, ec);
    if (ec) {
        std::filesystem::remove(file_path, ec);
        ec.clear();
        std::filesystem::rename(tmp_path, file_path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            if (error_out) *error_out = "Atomic replace failed for file: " + path_to_utf8(file_path);
            return false;
        }
    }
    return true;
}

std::optional<Project> load_project_file(const std::filesystem::path& file_path,
                                         std::string* error_out) {
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs.is_open()) {
        if (error_out) *error_out = "Unable to open file for reading: " + path_to_utf8(file_path);
        return std::nullopt;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return deserialize_project_from_json(oss.str(), error_out);
}

} // namespace observe::core
