#pragma once

#include "observe/core/project.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace observe::core {

enum class MatchContext {
    IntraGroup,
    InterGroup
};

struct FeatureCorrespondenceCandidate {
    std::string photo_a_id;
    std::string photo_b_id;
    std::string session_a;
    std::string session_b;
    SemanticClass class_a = SemanticClass::Static;
    SemanticClass class_b = SemanticClass::Static;
    std::string instance_id_a;
    std::string instance_id_b;
    bool prior_consistent = true;
};

struct MatchDecision {
    bool allowed = false;
    double weight = 0.0;
    std::string reason;
};

// Core semantic matcher rule evaluator implementing Brain Rule R-05.
[[nodiscard]] MatchDecision evaluate_correspondence(const SemanticPolicyMatrix& matrix,
                                                    const FeatureCorrespondenceCandidate& candidate,
                                                    MatchContext context);

struct PipelineContext {
    Project* project = nullptr;
    std::string target_group_id;
    std::vector<std::string> logs;
    std::size_t photos_with_priors = 0;
    std::size_t excluded_blurry_photos = 0;
    std::size_t valid_sfm_regions = 0;
    std::size_t excluded_regions = 0;
    std::size_t identified_regions = 0;
    std::size_t repetitive_regions = 0;
};

struct StageResult {
    bool success = true;
    std::string message;
};

using ProgressCallback = std::function<void(float progress_0_to_1, std::string_view status)>;

class IPipelineStage {
public:
    virtual ~IPipelineStage() = default;
    [[nodiscard]] virtual std::string_view id() const noexcept = 0;
    [[nodiscard]] virtual std::string_view display_name() const noexcept = 0;
    virtual StageResult execute(PipelineContext& ctx, const ProgressCallback& progress) = 0;
};

class SemanticValidationStage final : public IPipelineStage {
public:
    [[nodiscard]] std::string_view id() const noexcept override { return "observe.semantic_validation"; }
    [[nodiscard]] std::string_view display_name() const noexcept override { return "Semantic & Prior Validation"; }
    StageResult execute(PipelineContext& ctx, const ProgressCallback& progress) override;
};

class PipelineRunner {
public:
    void add_stage(std::unique_ptr<IPipelineStage> stage);
    [[nodiscard]] std::size_t stage_count() const noexcept { return stages_.size(); }
    StageResult run(PipelineContext& ctx, const ProgressCallback& progress = nullptr) const;

private:
    std::vector<std::unique_ptr<IPipelineStage>> stages_;
};

} // namespace observe::core
