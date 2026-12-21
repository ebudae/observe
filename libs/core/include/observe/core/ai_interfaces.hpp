#pragma once

#include "observe/core/project.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace observe::core {

// Decoupled AI provider interfaces (Rule R-03: manual first, AI pluggable later).

struct PosePriorProposal {
    std::string photo_id;
    CameraPose proposed_pose; // Must have Provenance::AiSuggested
};

class IAiPosePriorProvider {
public:
    virtual ~IAiPosePriorProvider() = default;
    [[nodiscard]] virtual std::string_view provider_name() const noexcept = 0;
    [[nodiscard]] virtual std::vector<PosePriorProposal> estimate_priors(const Project& project,
                                                                         std::string_view group_id) = 0;
};

class IAiSegmentationProvider {
public:
    virtual ~IAiSegmentationProvider() = default;
    [[nodiscard]] virtual std::string_view provider_name() const noexcept = 0;
    [[nodiscard]] virtual std::vector<SemanticRegion> segment_photo(const Photo& photo) = 0;
};

struct InstanceLinkProposal {
    std::string photo_a_id;
    std::string region_a_id;
    std::string photo_b_id;
    std::string region_b_id;
    std::string proposed_instance_id;
    double confidence = 0.0;
};

class IAiInstanceMatcher {
public:
    virtual ~IAiInstanceMatcher() = default;
    [[nodiscard]] virtual std::string_view provider_name() const noexcept = 0;
    [[nodiscard]] virtual std::vector<InstanceLinkProposal> propose_links(const Project& project,
                                                                          std::string_view group_id) = 0;
};

} // namespace observe::core
