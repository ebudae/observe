#include "observe/core/pipeline.hpp"

#include <algorithm>

namespace observe::core {

MatchDecision evaluate_correspondence(const SemanticPolicyMatrix& matrix,
                                      const FeatureCorrespondenceCandidate& candidate,
                                      MatchContext context) {
    const auto& pa = matrix.policy_for(candidate.class_a);
    const auto& pb = matrix.policy_for(candidate.class_b);

    const SfmUsage usage_a = (context == MatchContext::IntraGroup) ? pa.sfm_intra_group : pa.sfm_inter_group;
    const SfmUsage usage_b = (context == MatchContext::IntraGroup) ? pb.sfm_intra_group : pb.sfm_inter_group;

    if (usage_a == SfmUsage::Exclude || usage_b == SfmUsage::Exclude) {
        return {false, 0.0, "Excluded by semantic class policy"};
    }

    // Intermittent objects may assist intra-group pose calculation only within the same capture session.
    if (candidate.class_a == SemanticClass::Intermittent || candidate.class_b == SemanticClass::Intermittent) {
        if (context == MatchContext::InterGroup) {
            return {false, 0.0, "Intermittent class excluded from inter-group matching"};
        }
        if (candidate.session_a.empty() || candidate.session_a != candidate.session_b) {
            return {false, 0.0, "Intermittent class requires matching capture session"};
        }
    }

    // Check InstanceId agreement or conflict
    const bool has_id_a = !candidate.instance_id_a.empty();
    const bool has_id_b = !candidate.instance_id_b.empty();
    const bool same_id = has_id_a && has_id_b && (candidate.instance_id_a == candidate.instance_id_b);

    if (has_id_a && has_id_b && !same_id) {
        return {false, 0.0, "Conflicting InstanceId across candidate regions"};
    }

    if ((usage_a == SfmUsage::IdOnly || usage_b == SfmUsage::IdOnly) && !same_id) {
        return {false, 0.0, "Policy requires matching InstanceId"};
    }

    // Repetitive elements are gated by camera priors unless disambiguated by an explicit matching InstanceId.
    const bool needs_prior_gate =
        pa.requires_prior_gating || pb.requires_prior_gating ||
        usage_a == SfmUsage::PriorGated || usage_b == SfmUsage::PriorGated;

    if (needs_prior_gate && !same_id && !candidate.prior_consistent) {
        return {false, 0.0, "Repetitive / prior-gated region failed camera prior consistency"};
    }

    double weight = std::min(pa.sfm_weight, pb.sfm_weight);
    if (same_id) {
        weight = std::max(pa.sfm_weight, pb.sfm_weight) * 1.25;
        return {true, weight, "Matched with shared InstanceId anchor"};
    }

    return {true, weight, "Allowed by semantic policy"};
}

StageResult SemanticValidationStage::execute(PipelineContext& ctx, const ProgressCallback& progress) {
    if (!ctx.project) {
        return {false, "PipelineContext.project is null"};
    }

    std::string resolve_error;
    auto scene = ctx.project->resolve_group_scene(ctx.target_group_id, &resolve_error);
    if (!scene.has_value()) {
        return {false, "Failed to resolve target group: " + resolve_error};
    }

    ctx.photos_with_priors = 0;
    ctx.excluded_blurry_photos = 0;
    ctx.valid_sfm_regions = 0;
    ctx.excluded_regions = 0;
    ctx.identified_regions = 0;
    ctx.repetitive_regions = 0;

    const std::size_t total = scene->cameras.size();
    for (std::size_t i = 0; i < total; ++i) {
        const auto& cam = scene->cameras[i];
        const Photo* photo = ctx.project->find_photo(cam.photo_id);
        if (photo && photo->excluded_blurry) {
            ++ctx.excluded_blurry_photos;
            if (progress && total > 0) {
                progress(static_cast<float>(i + 1) / static_cast<float>(total), "Skipping excluded blurry photo");
            }
            continue;
        }

        if (cam.world_prior_pose.has_value()) {
            ++ctx.photos_with_priors;
        }

        if (photo) {
            for (const auto& reg : photo->regions) {
                const auto policy = ctx.project->effective_policy(cam.source_group_id, reg.semantic_class);
                if (policy.sfm_intra_group == SfmUsage::Exclude) {
                    ++ctx.excluded_regions;
                } else {
                    ++ctx.valid_sfm_regions;
                }
                if (!reg.instance_id.empty()) {
                    ++ctx.identified_regions;
                }
                if (reg.semantic_class == SemanticClass::Repetitive) {
                    ++ctx.repetitive_regions;
                }
            }
        }

        if (progress && total > 0) {
            progress(static_cast<float>(i + 1) / static_cast<float>(total), "Validating photo semantics");
        }
    }

    const std::size_t active_photos = total - ctx.excluded_blurry_photos;
    ctx.logs.push_back("Validated group '" + scene->group_name + "': " +
                       std::to_string(active_photos) + "/" + std::to_string(total) + " active photos (" +
                       std::to_string(ctx.excluded_blurry_photos) + " excluded blurry, " +
                       std::to_string(ctx.photos_with_priors) + " with priors), " +
                       std::to_string(ctx.valid_sfm_regions) + " SfM-eligible regions, " +
                       std::to_string(ctx.excluded_regions) + " excluded regions.");

    return {true, "Semantic validation completed"};
}

void PipelineRunner::add_stage(std::unique_ptr<IPipelineStage> stage) {
    if (stage) {
        stages_.push_back(std::move(stage));
    }
}

StageResult PipelineRunner::run(PipelineContext& ctx, const ProgressCallback& progress) const {
    for (std::size_t i = 0; i < stages_.size(); ++i) {
        const auto& stage = stages_[i];
        ctx.logs.push_back("Running stage [" + std::string(stage->id()) + "] " + std::string(stage->display_name()));

        auto stage_progress = [&](float p, std::string_view status) {
            if (progress && !stages_.empty()) {
                const float overall = (static_cast<float>(i) + p) / static_cast<float>(stages_.size());
                progress(overall, status);
            }
        };

        const StageResult res = stage->execute(ctx, stage_progress);
        if (!res.success) {
            ctx.logs.push_back("Stage failed: " + res.message);
            return res;
        }
    }
    return {true, "Pipeline finished successfully"};
}

} // namespace observe::core
