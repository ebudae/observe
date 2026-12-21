#pragma once

#include "observe/core/pipeline.hpp"
#include "observe/core/project.hpp"

#include <glm/glm.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace observe::sfm {

struct FeatureKeypoint {
    glm::dvec2 px{0.0, 0.0};    // Subpixel position in oriented photo pixel coordinates
    float scale = 1.0f;
    float angle_rad = 0.0f;
    float response = 0.0f;
    glm::vec3 color_rgb{0.8f, 0.8f, 0.8f};
    observe::core::SemanticClass semantic_class = observe::core::SemanticClass::Static;
    std::string instance_id;
    std::array<std::uint8_t, 128> sift_desc{};      // Quantized L2-normalized 128-D RootSIFT descriptor (scale 512)
    std::array<std::uint64_t, 4> binary_sig{0, 0, 0, 0}; // 256-bit SimHash of RootSIFT for ultra-fast coarse loop-closure
};

struct ImageFeatures {
    std::string photo_id;
    int orig_width = 0;
    int orig_height = 0;
    std::vector<FeatureKeypoint> keypoints;
};

struct FeatureMatch {
    std::uint32_t idx_a = 0;
    std::uint32_t idx_b = 0;
    int distance_sq = 0;        // Squared L2 distance on quantized 128-D RootSIFT
    double semantic_weight = 1.0;
};

struct FeatureExtractOptions {
    int max_image_dim = 1280;
    int max_keypoints = 2000;
    int num_octaves = 4;
    int scales_per_octave = 3;
};

// Extract multi-octave DoG + 128-D RootSIFT features from an in-memory RGBA image,
// filtering out excluded semantic classes (Sky, Dynamic, Person) according to Brain Rule R-05.
[[nodiscard]] ImageFeatures extract_features_from_rgba(
    const unsigned char* rgba,
    int img_w,
    int img_h,
    const observe::core::Project& project,
    const observe::core::Photo& photo,
    std::string_view group_id,
    const FeatureExtractOptions& opts = {});

// Loads an image file (Unicode-safe + EXIF orientation) and runs extract_features_from_rgba.
[[nodiscard]] ImageFeatures extract_features_from_file(
    const observe::core::Project& project,
    const observe::core::Photo& photo,
    std::string_view group_id,
    const std::filesystem::path& project_root,
    const FeatureExtractOptions& opts = {});

// Fast squared L2 distance between two 128-D quantized RootSIFT descriptors.
[[nodiscard]] int sift_l2_sq_dist(const std::array<std::uint8_t, 128>& a,
                                  const std::array<std::uint8_t, 128>& b) noexcept;

// Hamming distance between two 256-bit SimHash signatures (hardware POPCNT in C++20).
[[nodiscard]] int hamming_distance_256(const std::array<std::uint64_t, 4>& a,
                                       const std::array<std::uint64_t, 4>& b) noexcept;

// Semantic-gated Lowe ratio + mutual cross-check RootSIFT matcher using observe::core::evaluate_correspondence().
// If restrict_instance_id is non-empty, restricts matching strictly to keypoints carrying that #InstanceId.
[[nodiscard]] std::vector<FeatureMatch> match_image_features(
    const ImageFeatures& fa,
    const ImageFeatures& fb,
    const observe::core::Project& project,
    const observe::core::Photo& photo_a,
    const observe::core::Photo& photo_b,
    std::string_view group_id,
    bool prior_consistent = true,
    double ratio_thresh = 0.82,
    int max_l2_dist = 350,
    std::string_view restrict_instance_id = {});

} // namespace observe::sfm
