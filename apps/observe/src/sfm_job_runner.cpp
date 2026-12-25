#include "sfm_job_runner.hpp"

#include "asset_importers.hpp"
#include "observe/core/path_utf8.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <utility>

namespace observe::app {

SfmJobRunner::~SfmJobRunner() {
    cancel_and_join();
}

bool SfmJobRunner::is_running() const noexcept {
    return running_.load(std::memory_order_acquire);
}

SfmProgressSnapshot SfmJobRunner::progress() const {
    std::lock_guard<std::mutex> lk(mtx_);
    SfmProgressSnapshot snap = progress_;
    snap.running = running_.load(std::memory_order_acquire);
    return snap;
}

bool SfmJobRunner::start(observe::core::Project project_snapshot,
                         std::string group_id,
                         std::filesystem::path project_root,
                         observe::sfm::SfmOptions options) {
    if (running_.load(std::memory_order_acquire)) {
        return false;
    }
    if (worker_.joinable()) {
        worker_.join();
    }

    cancel_.store(false, std::memory_order_release);
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        result_.reset();
        mvs_result_.reset();
        mesh_result_.reset();
        stitch_result_.reset();
        texture_result_.reset();
        progress_.running = true;
        progress_.job_kind = ComputeJobKind::Sfm;
        progress_.fraction = 0.0f;
        progress_.stage = "Iniciando SfM";
        progress_.detail = "Preparando fotos del grupo...";
        progress_.group_id = group_id;
    }
    running_.store(true, std::memory_order_release);

    worker_ = std::thread([this,
                           proj = std::move(project_snapshot),
                           gid = std::move(group_id),
                           root = std::move(project_root),
                           opts = options]() mutable {
        auto cb = [this](const observe::sfm::SfmProgress& p) {
            std::lock_guard<std::mutex> lk(mtx_);
            progress_.fraction = p.fraction;
            progress_.stage = p.stage;
            progress_.detail = p.detail;
        };

        observe::sfm::SfmResult res = observe::sfm::SfmEngine::reconstruct_group(
            proj, gid, root, opts, &cancel_, cb);

        {
            std::lock_guard<std::mutex> lk(mtx_);
            result_ = std::move(res);
            progress_.running = false;
            progress_.fraction = 1.0f;
        }
        running_.store(false, std::memory_order_release);
        finished_kind_.store(static_cast<int>(ComputeJobKind::Sfm), std::memory_order_release);
    });

    return true;
}

bool SfmJobRunner::start_dense_mvs(observe::core::Project project_snapshot,
                                   std::string group_id,
                                   std::filesystem::path project_root,
                                   observe::sfm::MvsDenseOptions options) {
    if (running_.load(std::memory_order_acquire)) {
        return false;
    }
    if (worker_.joinable()) {
        worker_.join();
    }

    cancel_.store(false, std::memory_order_release);
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        result_.reset();
        mvs_result_.reset();
        mesh_result_.reset();
        stitch_result_.reset();
        texture_result_.reset();
        progress_.running = true;
        progress_.job_kind = ComputeJobKind::DenseMvs;
        progress_.fraction = 0.0f;
        progress_.stage = "Iniciando MVS Denso";
        progress_.detail = "Preparando vistas registradas y máscaras...";
        progress_.group_id = group_id;
    }
    running_.store(true, std::memory_order_release);

    worker_ = std::thread([this,
                           proj = std::move(project_snapshot),
                           gid = std::move(group_id),
                           root = std::move(project_root),
                           opts = std::move(options)]() mutable {
        auto cb = [this](const observe::sfm::SfmProgress& p) {
            std::lock_guard<std::mutex> lk(mtx_);
            progress_.fraction = p.fraction;
            progress_.stage = p.stage;
            progress_.detail = p.detail;
        };

        observe::sfm::MvsDenseOptions mvs_opts = std::move(opts);
        if (mvs_opts.enable_ai_depth_fill && !mvs_opts.mono_depth_cb) {
            const AiVisionStatus ai_st = AiVisionEngine::instance().status();
            if (ai_st.onnx_compiled && ai_st.depth_model_present) {
                static_assert(sizeof(glm::vec3) == 3u * sizeof(float), "glm::vec3 must be 3 packed floats");
                mvs_opts.mono_depth_cb = [](const std::string& /*photo_id*/,
                                            const glm::vec3* rgb01,
                                            int w,
                                            int h,
                                            std::vector<float>& out_rel_inv_depth) -> bool {
                    if (!rgb01 || w <= 2 || h <= 2) return false;
                    AiDepthResult dres = AiVisionEngine::instance().estimate_depth_rgb_f32(
                        reinterpret_cast<const float*>(rgb01), w, h, w, h);
                    if (!dres.ok || dres.rel_inv_depth.size() != static_cast<std::size_t>(w) * static_cast<std::size_t>(h)) {
                        return false;
                    }
                    out_rel_inv_depth = std::move(dres.rel_inv_depth);
                    return true;
                };
            }
        }

        observe::sfm::MvsDenseResult res = observe::sfm::MvsDenseEngine::reconstruct_dense_group(
            proj, gid, root, mvs_opts, &cancel_, cb);

        {
            std::lock_guard<std::mutex> lk(mtx_);
            mvs_result_ = std::move(res);
            progress_.running = false;
            progress_.fraction = 1.0f;
        }
        running_.store(false, std::memory_order_release);
        finished_kind_.store(static_cast<int>(ComputeJobKind::DenseMvs), std::memory_order_release);
    });

    return true;
}

bool SfmJobRunner::start_mesh_reconstruct(observe::core::Project project_snapshot,
                                          std::string group_id,
                                          observe::sfm::MeshReconstructOptions options) {
    if (running_.load(std::memory_order_acquire)) {
        return false;
    }
    if (worker_.joinable()) {
        worker_.join();
    }

    cancel_.store(false, std::memory_order_release);
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        result_.reset();
        mvs_result_.reset();
        mesh_result_.reset();
        stitch_result_.reset();
        texture_result_.reset();
        progress_.running = true;
        progress_.job_kind = ComputeJobKind::MeshReconstruct;
        progress_.fraction = 0.0f;
        progress_.stage = "Iniciando Malla 3D";
        progress_.detail = "Preparando volumen TSDF...";
        progress_.group_id = group_id;
    }
    running_.store(true, std::memory_order_release);

    worker_ = std::thread([this,
                           proj = std::move(project_snapshot),
                           gid = std::move(group_id),
                           opts = std::move(options)]() mutable {
        auto cb = [this](const observe::sfm::SfmProgress& p) {
            std::lock_guard<std::mutex> lk(mtx_);
            progress_.fraction = p.fraction;
            progress_.stage = p.stage;
            progress_.detail = p.detail;
        };

        observe::sfm::MeshReconstructResult res = observe::sfm::MeshReconstructor::reconstruct_group_mesh(
            proj, gid, opts, &cancel_, cb);

        {
            std::lock_guard<std::mutex> lk(mtx_);
            mesh_result_ = std::move(res);
            progress_.running = false;
            progress_.fraction = 1.0f;
        }
        running_.store(false, std::memory_order_release);
        finished_kind_.store(static_cast<int>(ComputeJobKind::MeshReconstruct), std::memory_order_release);
    });

    return true;
}

bool SfmJobRunner::start_instance_submesh(observe::core::Project project_snapshot,
                                          std::string group_id,
                                          std::string instance_id,
                                          observe::sfm::MeshReconstructOptions options) {
    if (running_.load(std::memory_order_acquire)) {
        return false;
    }
    if (worker_.joinable()) {
        worker_.join();
    }

    cancel_.store(false, std::memory_order_release);
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        result_.reset();
        mvs_result_.reset();
        mesh_result_.reset();
        stitch_result_.reset();
        texture_result_.reset();
        progress_.running = true;
        progress_.job_kind = ComputeJobKind::MeshReconstruct;
        progress_.fraction = 0.0f;
        progress_.stage = "Sub-Malla #" + instance_id;
        progress_.detail = "Aislando puntos 3D y máscaras del objeto...";
        progress_.group_id = group_id;
    }
    running_.store(true, std::memory_order_release);

    worker_ = std::thread([this,
                           proj = std::move(project_snapshot),
                           gid = std::move(group_id),
                           iid = std::move(instance_id),
                           opts = std::move(options)]() mutable {
        auto cb = [this](const observe::sfm::SfmProgress& p) {
            std::lock_guard<std::mutex> lk(mtx_);
            progress_.fraction = p.fraction;
            progress_.stage = p.stage;
            progress_.detail = p.detail;
        };

        observe::sfm::MeshReconstructResult res = observe::sfm::MeshReconstructor::extract_instance_submesh(
            proj, gid, iid, opts, &cancel_, cb);

        {
            std::lock_guard<std::mutex> lk(mtx_);
            mesh_result_ = std::move(res);
            progress_.running = false;
            progress_.fraction = 1.0f;
        }
        running_.store(false, std::memory_order_release);
        finished_kind_.store(static_cast<int>(ComputeJobKind::MeshReconstruct), std::memory_order_release);
    });

    return true;
}

bool SfmJobRunner::start_visual_island_stitch(observe::core::Project project_snapshot,
                                              std::string group_id,
                                              std::filesystem::path project_root,
                                              std::string island_a_id,
                                              std::string island_b_id) {
    if (running_.load(std::memory_order_acquire)) {
        return false;
    }
    if (worker_.joinable()) {
        worker_.join();
    }

    cancel_.store(false, std::memory_order_release);
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        result_.reset();
        mvs_result_.reset();
        mesh_result_.reset();
        stitch_result_.reset();
        texture_result_.reset();
        progress_.running = true;
        progress_.job_kind = ComputeJobKind::IslandStitchVisual;
        progress_.fraction = 0.0f;
        progress_.stage = "Auto-Unir Islas";
        progress_.detail = "Comparando rasgos RootSIFT entre islas...";
        progress_.group_id = group_id;
    }
    running_.store(true, std::memory_order_release);

    worker_ = std::thread([this,
                           proj = std::move(project_snapshot),
                           gid = std::move(group_id),
                           root = std::move(project_root),
                           ia = std::move(island_a_id),
                           ib = std::move(island_b_id)]() mutable {
        auto cb = [this](const observe::sfm::SfmProgress& p) {
            std::lock_guard<std::mutex> lk(mtx_);
            progress_.fraction = p.fraction;
            progress_.stage = p.stage;
            progress_.detail = p.detail;
        };

        observe::sfm::IslandStitchResult sres = observe::sfm::auto_stitch_sfm_islands_visual(
            proj, gid, root, ia, ib, &cancel_, cb);

        {
            std::lock_guard<std::mutex> lk(mtx_);
            stitch_result_ = VisualStitchJobResult{gid, ia, ib, std::move(sres)};
            progress_.running = false;
            progress_.fraction = 1.0f;
        }
        running_.store(false, std::memory_order_release);
        finished_kind_.store(static_cast<int>(ComputeJobKind::IslandStitchVisual), std::memory_order_release);
    });

    return true;
}

bool SfmJobRunner::start_texture_bake(observe::core::Project project_snapshot,
                                      std::string group_id,
                                      std::filesystem::path project_root,
                                      std::filesystem::path out_atlas_png,
                                      observe::sfm::TextureBakeOptions options) {
    if (running_.load(std::memory_order_acquire)) {
        return false;
    }
    if (worker_.joinable()) {
        worker_.join();
    }

    cancel_.store(false, std::memory_order_release);
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        result_.reset();
        mvs_result_.reset();
        mesh_result_.reset();
        stitch_result_.reset();
        texture_result_.reset();
        progress_.running = true;
        progress_.job_kind = ComputeJobKind::TextureBake;
        progress_.fraction = 0.0f;
        progress_.stage = "Iniciando Textura UV";
        progress_.detail = "Cargando fotos calibradas para proyectar sobre la malla...";
        progress_.group_id = group_id;
    }
    running_.store(true, std::memory_order_release);

    worker_ = std::thread([this,
                           proj = std::move(project_snapshot),
                           gid = std::move(group_id),
                           root = std::move(project_root),
                           out_png = std::move(out_atlas_png),
                           opts = std::move(options)]() mutable {
        auto cb = [this](const observe::sfm::SfmProgress& p) {
            std::lock_guard<std::mutex> lk(mtx_);
            progress_.fraction = p.fraction;
            progress_.stage = p.stage;
            progress_.detail = p.detail;
        };

        observe::sfm::TextureBakeResult tres = observe::sfm::MeshTextureBaker::bake_group_mesh_texture(
            proj, gid, root, out_png, opts, &cancel_, cb);

        {
            std::lock_guard<std::mutex> lk(mtx_);
            texture_result_ = std::move(tres);
            progress_.running = false;
            progress_.fraction = 1.0f;
        }
        running_.store(false, std::memory_order_release);
        finished_kind_.store(static_cast<int>(ComputeJobKind::TextureBake), std::memory_order_release);
    });

    return true;
}

bool SfmJobRunner::start_ai_segment_group(observe::core::Project project_snapshot,
                                          std::string group_id,
                                          std::filesystem::path project_root,
                                          AiSegmentOptions options,
                                          bool skip_reviewed) {
    if (running_.load(std::memory_order_acquire)) {
        return false;
    }
    if (worker_.joinable()) {
        worker_.join();
    }

    cancel_.store(false, std::memory_order_release);
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        result_.reset();
        mvs_result_.reset();
        mesh_result_.reset();
        stitch_result_.reset();
        texture_result_.reset();
        ai_segment_result_.reset();
        ai_download_result_.reset();
        progress_.running = true;
        progress_.job_kind = ComputeJobKind::AiSegmentGroup;
        progress_.fraction = 0.0f;
        progress_.stage = "Auto-Segmentando IA";
        progress_.detail = "Inicializando motor ONNX / DirectML...";
        progress_.group_id = group_id;
    }
    running_.store(true, std::memory_order_release);

    worker_ = std::thread([this,
                           proj = std::move(project_snapshot),
                           gid = std::move(group_id),
                           root = std::move(project_root),
                           opts = options,
                           skip_rev = skip_reviewed]() mutable {
        const auto t0 = std::chrono::steady_clock::now();
        AiBatchSegmentResult bres;
        bres.group_id = gid;

        const observe::core::Group* grp = proj.find_group(gid);
        if (!grp) {
            bres.error = "Grupo no encontrado.";
        } else {
            std::vector<observe::core::Photo*> targets;
            for (const auto& pid : grp->photo_ids) {
                if (observe::core::Photo* ph = proj.find_photo(pid)) {
                    if (ph->excluded_blurry) continue;
                    if (skip_rev && ph->mask_review_state == observe::core::MaskReviewState::Reviewed) continue;
                    targets.push_back(ph);
                }
            }

            if (targets.empty()) {
                bres.success = true;
                bres.summary = "No hay fotos pendientes de segmentar en el grupo.";
            } else {
                const std::size_t total = targets.size();
                for (std::size_t i = 0; i < total; ++i) {
                    if (cancel_.load(std::memory_order_acquire)) {
                        bres.cancelled = true;
                        break;
                    }
                    observe::core::Photo* ph = targets[i];
                    {
                        std::lock_guard<std::mutex> lk(mtx_);
                        progress_.fraction = static_cast<float>(i) / static_cast<float>(total);
                        progress_.stage = "IA Capas (" + std::to_string(i + 1) + "/" + std::to_string(total) + ")";
                        progress_.detail = ph->name;
                    }

                    // Ensure existing mask on disk is loaded first so Rule R-03 never overwrites manual strokes!
                    ph->ensure_bitmap_mask(768);
                    if (!ph->class_mask_file_path.empty() && !ph->mask_dirty) {
                        std::filesystem::path mp = observe::core::path_from_utf8(ph->class_mask_file_path);
                        if (mp.is_relative() && !root.empty()) mp = root / mp;
                        (void)load_class_mask_png(ph->bitmap_mask, mp);
                    }

                    const int mw = ph->bitmap_mask.width();
                    const int mh = ph->bitmap_mask.height();
                    std::vector<unsigned char> img_rgba;
                    if (!decode_photo_rgba_for_mask(*ph, root, mw, mh, img_rgba)) {
                        continue;
                    }

                    const AiSceneSegmentResult sres = AiVisionEngine::instance().segment_scene_rgba(
                        img_rgba.data(), mw, mh, mw, mh, opts);
                    ++bres.photos_processed;
                    if (!sres.ok) continue;

                    bres.backend_name = sres.backend_name;
                    bres.used_neural_model = bres.used_neural_model || sres.used_neural_model;
                    const std::size_t min_cnt = static_cast<std::size_t>(std::max(16, (mw * mh) / 400)); // >= 0.25%
                    if (sres.person_px >= min_cnt) ++bres.person_photos;
                    if (sres.vehicle_px >= min_cnt) ++bres.vehicle_photos;
                    if (sres.sky_px >= min_cnt) ++bres.sky_photos;
                    if (sres.tree_px >= min_cnt) ++bres.tree_photos;
                    if (sres.ground_px >= min_cnt) ++bres.ground_photos;
                    if (sres.reflective_px >= min_cnt) ++bres.reflective_photos;

                    // Strictly Rule R-03: paints ONLY unassigned (0) pixels!
                    const std::size_t painted = ph->bitmap_mask.apply_ai_class_suggestions(
                        sres.labels.data(), sres.labels.size());
                    if (painted > 0) {
                        ++bres.photos_updated;
                        // Persist mask PNG cleanly next to project so SfM / MVS / Texture read it immediately
                        std::string rel_path = ph->class_mask_file_path;
                        if (rel_path.empty()) {
                            rel_path = "masks/mask_" + sanitize_filename_component(ph->id) + ".png";
                        }
                        if (!root.empty()) {
                            std::filesystem::path save_p = observe::core::path_from_utf8(rel_path);
                            if (save_p.is_relative()) save_p = root / save_p;
                            (void)save_class_mask_png(ph->bitmap_mask, save_p);
                        }
                        AiBatchPhotoMaskUpdate upd;
                        upd.photo_id = ph->id;
                        upd.width = mw;
                        upd.height = mh;
                        upd.class_map = ph->bitmap_mask.class_map();
                        upd.layer_bits = ph->bitmap_mask.layer_bits();
                        upd.instance_bits = ph->bitmap_mask.instance_bits();
                        upd.instance_palette = ph->bitmap_mask.instance_palette();
                        upd.saved_mask_rel_path = rel_path;
                        bres.updates.push_back(std::move(upd));
                    }
                }

                bres.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                bres.success = !bres.cancelled;
                std::ostringstream oss;
                oss << "IA Capas [" << (bres.backend_name.empty() ? "Heuristica" : bres.backend_name) << "]: "
                    << bres.photos_updated << "/" << bres.photos_processed << " fotos etiquetadas ("
                    << std::fixed << std::setprecision(1) << bres.elapsed_seconds << "s) — "
                    << "Personas:" << bres.person_photos
                    << " Vehic:" << bres.vehicle_photos
                    << " Cielo:" << bres.sky_photos
                    << " Arbol:" << bres.tree_photos
                    << " Suelo:" << bres.ground_photos
                    << " Reflejo:" << bres.reflective_photos;
                bres.summary = oss.str();
            }
        }

        {
            std::lock_guard<std::mutex> lk(mtx_);
            ai_segment_result_ = std::move(bres);
            progress_.running = false;
            progress_.fraction = 1.0f;
        }
        running_.store(false, std::memory_order_release);
        finished_kind_.store(static_cast<int>(ComputeJobKind::AiSegmentGroup), std::memory_order_release);
    });

    return true;
}

bool SfmJobRunner::start_ai_model_download() {
    if (running_.load(std::memory_order_acquire)) {
        return false;
    }
    if (worker_.joinable()) {
        worker_.join();
    }

    cancel_.store(false, std::memory_order_release);
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        result_.reset();
        mvs_result_.reset();
        mesh_result_.reset();
        stitch_result_.reset();
        texture_result_.reset();
        ai_segment_result_.reset();
        ai_download_result_.reset();
        progress_.running = true;
        progress_.job_kind = ComputeJobKind::AiModelDownload;
        progress_.fraction = 0.0f;
        progress_.stage = "Descargando IA";
        progress_.detail = "Conectando con HuggingFace (MIT/Apache-2.0)...";
        progress_.group_id.clear();
    }
    running_.store(true, std::memory_order_release);

    worker_ = std::thread([this]() {
        AiDownloadJobResult dres;
        std::string err;
        const bool ok = AiVisionEngine::instance().download_missing_models(
            &cancel_,
            [this](float f, const std::string& detail) {
                std::lock_guard<std::mutex> lk(mtx_);
                progress_.fraction = f;
                progress_.stage = "Descargando IA";
                progress_.detail = detail;
            },
            &err);
        dres.cancelled = cancel_.load(std::memory_order_acquire);
        dres.success = ok && !dres.cancelled;
        dres.error = err;
        dres.summary = dres.success
            ? "Modelos IA listos (ADE20K + MobileSAM + Depth Anything V2 Small, licencias MIT/Apache-2.0)."
            : err;

        {
            std::lock_guard<std::mutex> lk(mtx_);
            ai_download_result_ = std::move(dres);
            progress_.running = false;
            progress_.fraction = 1.0f;
        }
        running_.store(false, std::memory_order_release);
        finished_kind_.store(static_cast<int>(ComputeJobKind::AiModelDownload), std::memory_order_release);
    });

    return true;
}

bool SfmJobRunner::start_video_import(std::string group_id,
                                      std::filesystem::path video_path,
                                      std::filesystem::path output_dir,
                                      VideoImportOptions options,
                                      bool replace_existing_photos) {
    if (running_.load(std::memory_order_acquire)) {
        return false;
    }
    if (worker_.joinable()) {
        worker_.join();
    }

    cancel_.store(false, std::memory_order_release);
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        result_.reset();
        mvs_result_.reset();
        mesh_result_.reset();
        stitch_result_.reset();
        texture_result_.reset();
        ai_segment_result_.reset();
        ai_download_result_.reset();
        video_import_result_.reset();
        progress_.running = true;
        progress_.job_kind = ComputeJobKind::VideoImport;
        progress_.fraction = 0.0f;
        progress_.stage = "Importando Video";
        progress_.detail = "Abriendo decodificador hardware Media Foundation...";
        progress_.group_id = group_id;
    }
    running_.store(true, std::memory_order_release);

    worker_ = std::thread([this,
                           gid = std::move(group_id),
                           vpath = std::move(video_path),
                           odir = std::move(output_dir),
                           opts = options,
                           replace = replace_existing_photos]() mutable {
        VideoImportResult vres = extract_sharp_frames_from_video(
            vpath,
            odir,
            opts,
            &cancel_,
            [this](float f, const std::string& detail) {
                std::lock_guard<std::mutex> lk(mtx_);
                progress_.fraction = f;
                progress_.stage = "Importando Video";
                progress_.detail = detail;
            });

        VideoImportJobResult jres;
        jres.group_id = std::move(gid);
        jres.output_dir = std::move(odir);
        jres.replace_existing_photos = replace;
        jres.import_res = std::move(vres);

        {
            std::lock_guard<std::mutex> lk(mtx_);
            video_import_result_ = std::move(jres);
            progress_.running = false;
            progress_.fraction = 1.0f;
        }
        running_.store(false, std::memory_order_release);
        finished_kind_.store(static_cast<int>(ComputeJobKind::VideoImport), std::memory_order_release);
    });

    return true;
}

bool SfmJobRunner::start_full_auto_pipeline(observe::core::Project project_snapshot,
                                            std::string group_id,
                                            std::filesystem::path project_root,
                                            FullAutoPipelineOptions options) {
    if (running_.load(std::memory_order_acquire)) {
        return false;
    }
    if (worker_.joinable()) {
        worker_.join();
    }

    cancel_.store(false, std::memory_order_release);
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        result_.reset();
        mvs_result_.reset();
        mesh_result_.reset();
        stitch_result_.reset();
        texture_result_.reset();
        ai_segment_result_.reset();
        ai_download_result_.reset();
        video_import_result_.reset();
        full_auto_result_.reset();
        progress_.running = true;
        progress_.job_kind = ComputeJobKind::FullAutoPipeline;
        progress_.fraction = 0.0f;
        progress_.stage = "Pipeline 1-Clic";
        progress_.detail = "Preparando reconstruccion automatica completa...";
        progress_.group_id = group_id;
    }
    running_.store(true, std::memory_order_release);

    worker_ = std::thread([this,
                           proj = std::move(project_snapshot),
                           gid = std::move(group_id),
                           root = std::move(project_root),
                           opts = std::move(options)]() mutable {
        const auto t_all0 = std::chrono::steady_clock::now();
        FullAutoPipelineResult out;
        out.group_id = gid;
        out.sfm_additive_used = opts.sfm_opts.additive_only;

        const float w_ai   = opts.run_ai_segment ? 0.10f : 0.0f;
        const float w_sfm  = opts.run_sfm        ? 0.24f : 0.0f;
        const float w_mvs  = opts.run_mvs        ? 0.40f : 0.0f;
        const float w_mesh = opts.run_mesh       ? 0.14f : 0.0f;
        const float w_tex  = opts.run_texture    ? 0.12f : 0.0f;
        const float w_sum  = std::max(1e-4f, w_ai + w_sfm + w_mvs + w_mesh + w_tex);

        const int total_steps =
            (opts.run_ai_segment ? 1 : 0) +
            (opts.run_sfm ? 1 : 0) +
            (opts.run_mvs ? 1 : 0) +
            (opts.run_mesh ? 1 : 0) +
            (opts.run_texture ? 1 : 0);
        int cur_step = 0;
        float base_frac = 0.0f;

        auto make_step_cb = [this](int step_num, int step_total, const char* tag, float f0, float fw) {
            return [this, step_num, step_total, tag, f0, fw](const observe::sfm::SfmProgress& p) {
                std::lock_guard<std::mutex> lk(mtx_);
                progress_.fraction = std::clamp(f0 + std::clamp(p.fraction, 0.0f, 1.0f) * fw, 0.0f, 0.999f);
                progress_.stage = "[" + std::to_string(step_num) + "/" + std::to_string(step_total) + "] " +
                                  std::string(tag) + (p.stage.empty() ? "" : (" - " + p.stage));
                progress_.detail = p.detail;
            };
        };

        std::vector<std::string> step_summaries;
        bool aborted = false;

        // ==================== STAGE 1: AI Semantic Pre-Segmentation (Rule R-03 safe) ====================
        if (!aborted && opts.run_ai_segment) {
            ++cur_step;
            const float fw = w_ai / w_sum;
            const auto t0 = std::chrono::steady_clock::now();
            AiBatchSegmentResult bres;
            bres.group_id = gid;
            if (const observe::core::Group* grp = proj.find_group(gid)) {
                std::vector<observe::core::Photo*> targets;
                for (const auto& pid : grp->photo_ids) {
                    if (observe::core::Photo* ph = proj.find_photo(pid)) {
                        if (ph->excluded_blurry) continue;
                        if (opts.skip_reviewed_ai &&
                            ph->mask_review_state == observe::core::MaskReviewState::Reviewed) {
                            continue;
                        }
                        targets.push_back(ph);
                    }
                }
                const std::size_t total = targets.size();
                for (std::size_t i = 0; i < total; ++i) {
                    if (cancel_.load(std::memory_order_acquire)) {
                        bres.cancelled = true;
                        out.cancelled = true;
                        aborted = true;
                        break;
                    }
                    observe::core::Photo* ph = targets[i];
                    {
                        std::lock_guard<std::mutex> lk(mtx_);
                        const float local_f = static_cast<float>(i) / static_cast<float>(std::max<std::size_t>(1, total));
                        progress_.fraction = std::clamp(base_frac + local_f * fw, 0.0f, 0.999f);
                        progress_.stage = "[" + std::to_string(cur_step) + "/" + std::to_string(total_steps) +
                                          "] IA Capas (" + std::to_string(i + 1) + "/" + std::to_string(total) + ")";
                        progress_.detail = ph->name;
                    }
                    ph->ensure_bitmap_mask(768);
                    if (!ph->class_mask_file_path.empty() && !ph->mask_dirty) {
                        std::filesystem::path mp = observe::core::path_from_utf8(ph->class_mask_file_path);
                        if (mp.is_relative() && !root.empty()) mp = root / mp;
                        (void)load_class_mask_png(ph->bitmap_mask, mp);
                    }
                    const int mw = ph->bitmap_mask.width();
                    const int mh = ph->bitmap_mask.height();
                    std::vector<unsigned char> img_rgba;
                    if (!decode_photo_rgba_for_mask(*ph, root, mw, mh, img_rgba)) continue;

                    const AiSceneSegmentResult sres = AiVisionEngine::instance().segment_scene_rgba(
                        img_rgba.data(), mw, mh, mw, mh, opts.ai_opts);
                    ++bres.photos_processed;
                    if (!sres.ok) continue;

                    bres.backend_name = sres.backend_name;
                    bres.used_neural_model = bres.used_neural_model || sres.used_neural_model;
                    const std::size_t min_cnt = static_cast<std::size_t>(std::max(16, (mw * mh) / 400));
                    if (sres.person_px >= min_cnt) ++bres.person_photos;
                    if (sres.vehicle_px >= min_cnt) ++bres.vehicle_photos;
                    if (sres.sky_px >= min_cnt) ++bres.sky_photos;
                    if (sres.tree_px >= min_cnt) ++bres.tree_photos;
                    if (sres.ground_px >= min_cnt) ++bres.ground_photos;
                    if (sres.reflective_px >= min_cnt) ++bres.reflective_photos;

                    // Strictly Rule R-03: paints ONLY unassigned pixels!
                    const std::size_t painted = ph->bitmap_mask.apply_ai_class_suggestions(
                        sres.labels.data(), sres.labels.size());
                    if (painted > 0) {
                        ++bres.photos_updated;
                        std::string rel_path = ph->class_mask_file_path;
                        if (rel_path.empty()) {
                            rel_path = "masks/mask_" + sanitize_filename_component(ph->id) + ".png";
                        }
                        ph->class_mask_file_path = rel_path;
                        if (!root.empty()) {
                            std::filesystem::path save_p = observe::core::path_from_utf8(rel_path);
                            if (save_p.is_relative()) save_p = root / save_p;
                            (void)save_class_mask_png(ph->bitmap_mask, save_p);
                        }
                        AiBatchPhotoMaskUpdate upd;
                        upd.photo_id = ph->id;
                        upd.width = mw;
                        upd.height = mh;
                        upd.class_map = ph->bitmap_mask.class_map();
                        upd.layer_bits = ph->bitmap_mask.layer_bits();
                        upd.instance_bits = ph->bitmap_mask.instance_bits();
                        upd.instance_palette = ph->bitmap_mask.instance_palette();
                        upd.saved_mask_rel_path = rel_path;
                        bres.updates.push_back(std::move(upd));
                    }
                }
                bres.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                bres.success = !bres.cancelled;
                if (bres.success) {
                    step_summaries.push_back("IA:" + std::to_string(bres.photos_updated) + "f");
                }
            }
            out.ai_result = std::move(bres);
            base_frac += fw;
        }

        // ==================== STAGE 2: SfM Calibration & Sparse Cloud ====================
        if (!aborted && opts.run_sfm) {
            ++cur_step;
            const float fw = w_sfm / w_sum;
            auto cb = make_step_cb(cur_step, total_steps, "SfM", base_frac, fw);
            observe::sfm::SfmResult sres = observe::sfm::SfmEngine::reconstruct_group(
                proj, gid, root, opts.sfm_opts, &cancel_, cb);
            if (sres.cancelled) {
                out.cancelled = true;
                aborted = true;
            } else if (!sres.success) {
                out.error = "Pipeline detenido en SfM: " + sres.error;
                aborted = true;
            } else {
                observe::sfm::apply_sfm_result_to_project(proj, gid, sres, opts.sfm_opts.additive_only);
                step_summaries.push_back("SfM:" + std::to_string(sres.registered_photos) + "/" +
                                         std::to_string(sres.total_active_photos) + "cam");
            }
            out.sfm_result = std::move(sres);
            base_frac += fw;
        }

        // ==================== STAGE 3: Semantic Dense MVS + Depth Anything V2 ====================
        if (!aborted && opts.run_mvs) {
            ++cur_step;
            const float fw = w_mvs / w_sum;
            auto cb = make_step_cb(cur_step, total_steps, "MVS Denso", base_frac, fw);
            observe::sfm::MvsDenseOptions mvs_opts = opts.mvs_opts;
            if (mvs_opts.enable_ai_depth_fill && !mvs_opts.mono_depth_cb) {
                const AiVisionStatus ai_st = AiVisionEngine::instance().status();
                if (ai_st.onnx_compiled && ai_st.depth_model_present) {
                    static_assert(sizeof(glm::vec3) == 3u * sizeof(float), "glm::vec3 must be 3 packed floats");
                    mvs_opts.mono_depth_cb = [](const std::string& /*photo_id*/,
                                                const glm::vec3* rgb01,
                                                int w,
                                                int h,
                                                std::vector<float>& out_rel_inv_depth) -> bool {
                        if (!rgb01 || w <= 2 || h <= 2) return false;
                        AiDepthResult dres = AiVisionEngine::instance().estimate_depth_rgb_f32(
                            reinterpret_cast<const float*>(rgb01), w, h, w, h);
                        if (!dres.ok || dres.rel_inv_depth.size() != static_cast<std::size_t>(w) * static_cast<std::size_t>(h)) {
                            return false;
                        }
                        out_rel_inv_depth = std::move(dres.rel_inv_depth);
                        return true;
                    };
                }
            }
            observe::sfm::MvsDenseResult mres = observe::sfm::MvsDenseEngine::reconstruct_dense_group(
                proj, gid, root, mvs_opts, &cancel_, cb);
            if (mres.cancelled) {
                out.cancelled = true;
                aborted = true;
            } else if (!mres.success) {
                out.error = "Pipeline detenido en MVS: " + mres.error;
                aborted = true;
            } else {
                observe::sfm::apply_mvs_dense_to_project(proj, gid, mres);
                step_summaries.push_back("MVS:" + std::to_string(mres.dense_points.size()) + "pts");
            }
            out.mvs_result = std::move(mres);
            base_frac += fw;
        }

        // ==================== STAGE 4: TSDF Surface Mesh Reconstruction ====================
        if (!aborted && opts.run_mesh) {
            ++cur_step;
            const float fw = w_mesh / w_sum;
            auto cb = make_step_cb(cur_step, total_steps, "Malla TSDF", base_frac, fw);
            observe::sfm::MeshReconstructResult meshres = observe::sfm::MeshReconstructor::reconstruct_group_mesh(
                proj, gid, opts.mesh_opts, &cancel_, cb);
            if (meshres.cancelled) {
                out.cancelled = true;
                aborted = true;
            } else if (!meshres.success) {
                out.error = "Pipeline detenido en Malla 3D: " + meshres.error;
                aborted = true;
            } else {
                observe::sfm::apply_mesh_result_to_project(proj, gid, meshres);
                step_summaries.push_back("Malla:" + std::to_string(meshres.triangle_count) + "tris");
            }
            out.mesh_result = std::move(meshres);
            base_frac += fw;
        }

        // ==================== STAGE 5: UV Photographic Texture Atlas + Seam Levelling ====================
        if (!aborted && opts.run_texture) {
            ++cur_step;
            const float fw = w_tex / w_sum;
            auto cb = make_step_cb(cur_step, total_steps, "Textura UV", base_frac, fw);
            observe::sfm::TextureBakeResult tres = observe::sfm::MeshTextureBaker::bake_group_mesh_texture(
                proj, gid, root, opts.out_atlas_png, opts.tex_opts, &cancel_, cb);
            if (tres.cancelled) {
                out.cancelled = true;
                aborted = true;
            } else if (!tres.success) {
                out.error = "Pipeline detenido en Textura UV: " + tres.error;
                aborted = true;
            } else {
                observe::sfm::apply_texture_bake_to_project(proj, gid, tres);
                step_summaries.push_back("Atlas:" + std::to_string(tres.atlas_width) + "px");
            }
            out.texture_result = std::move(tres);
            base_frac += fw;
        }

        out.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all0).count();
        out.success = !aborted && !out.cancelled;

        std::ostringstream oss;
        oss << (out.success ? "Pipeline 1-Clic completado" : (out.cancelled ? "Pipeline 1-Clic cancelado" : "Pipeline 1-Clic parcial"))
            << " (" << std::fixed << std::setprecision(1) << out.elapsed_seconds << "s)";
        if (!step_summaries.empty()) {
            oss << " — ";
            for (std::size_t i = 0; i < step_summaries.size(); ++i) {
                if (i > 0) oss << " | ";
                oss << step_summaries[i];
            }
        }
        out.summary = oss.str();

        {
            std::lock_guard<std::mutex> lk(mtx_);
            full_auto_result_ = std::move(out);
            progress_.running = false;
            progress_.fraction = 1.0f;
        }
        running_.store(false, std::memory_order_release);
        finished_kind_.store(static_cast<int>(ComputeJobKind::FullAutoPipeline), std::memory_order_release);
    });

    return true;
}

void SfmJobRunner::request_cancel() noexcept {
    cancel_.store(true, std::memory_order_release);
}

void SfmJobRunner::cancel_and_join() {
    cancel_.store(true, std::memory_order_release);
    if (worker_.joinable()) {
        worker_.join();
    }
    running_.store(false, std::memory_order_release);
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    result_.reset();
    mvs_result_.reset();
    mesh_result_.reset();
    stitch_result_.reset();
    texture_result_.reset();
    ai_segment_result_.reset();
    ai_download_result_.reset();
    video_import_result_.reset();
    full_auto_result_.reset();
    progress_.running = false;
    progress_.job_kind = ComputeJobKind::None;
}

std::optional<observe::sfm::SfmResult> SfmJobRunner::take_finished_result() {
    if (finished_kind_.load(std::memory_order_acquire) != static_cast<int>(ComputeJobKind::Sfm)) {
        return std::nullopt;
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    auto out = std::move(result_);
    result_.reset();
    return out;
}

std::optional<observe::sfm::MvsDenseResult> SfmJobRunner::take_finished_mvs_result() {
    if (finished_kind_.load(std::memory_order_acquire) != static_cast<int>(ComputeJobKind::DenseMvs)) {
        return std::nullopt;
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    auto out = std::move(mvs_result_);
    mvs_result_.reset();
    return out;
}

std::optional<observe::sfm::MeshReconstructResult> SfmJobRunner::take_finished_mesh_result() {
    if (finished_kind_.load(std::memory_order_acquire) != static_cast<int>(ComputeJobKind::MeshReconstruct)) {
        return std::nullopt;
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    auto out = std::move(mesh_result_);
    mesh_result_.reset();
    return out;
}

std::optional<VisualStitchJobResult> SfmJobRunner::take_finished_stitch_result() {
    if (finished_kind_.load(std::memory_order_acquire) != static_cast<int>(ComputeJobKind::IslandStitchVisual)) {
        return std::nullopt;
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    auto out = std::move(stitch_result_);
    stitch_result_.reset();
    return out;
}

std::optional<observe::sfm::TextureBakeResult> SfmJobRunner::take_finished_texture_result() {
    if (finished_kind_.load(std::memory_order_acquire) != static_cast<int>(ComputeJobKind::TextureBake)) {
        return std::nullopt;
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    auto out = std::move(texture_result_);
    texture_result_.reset();
    return out;
}

std::optional<AiBatchSegmentResult> SfmJobRunner::take_finished_ai_segment_result() {
    if (finished_kind_.load(std::memory_order_acquire) != static_cast<int>(ComputeJobKind::AiSegmentGroup)) {
        return std::nullopt;
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    auto out = std::move(ai_segment_result_);
    ai_segment_result_.reset();
    return out;
}

std::optional<AiDownloadJobResult> SfmJobRunner::take_finished_ai_download_result() {
    if (finished_kind_.load(std::memory_order_acquire) != static_cast<int>(ComputeJobKind::AiModelDownload)) {
        return std::nullopt;
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    auto out = std::move(ai_download_result_);
    ai_download_result_.reset();
    return out;
}

std::optional<VideoImportJobResult> SfmJobRunner::take_finished_video_import_result() {
    if (finished_kind_.load(std::memory_order_acquire) != static_cast<int>(ComputeJobKind::VideoImport)) {
        return std::nullopt;
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    auto out = std::move(video_import_result_);
    video_import_result_.reset();
    return out;
}

std::optional<FullAutoPipelineResult> SfmJobRunner::take_finished_full_auto_result() {
    if (finished_kind_.load(std::memory_order_acquire) != static_cast<int>(ComputeJobKind::FullAutoPipeline)) {
        return std::nullopt;
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    auto out = std::move(full_auto_result_);
    full_auto_result_.reset();
    return out;
}

} // namespace observe::app
