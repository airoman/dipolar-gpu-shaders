// ============================================================================
// bench_vulkan_gpu_compute.cpp
// Hardware Vulkan 1.2+ Interleaved Compute Benchmark (Multi-GPU + CSV/JSON + Lock-Clocks)
//
// Features:
//   - `--device <idx>` or `--all-devices`: run across discrete (NVIDIA) AND integrated (AMD) GPUs!
//   - `--lock-clocks`: attempts `nvidia-smi -lgc 2550,2550` (restoring `-rgc` on exit),
//     cleanly falling back to single-submission interleaved A/B mode if non-Administrator.
//   - `--export-csv <path>` & `--export-json <path>`: writes all 25 per-trial paired
//     timestamps (`base_ms`, `dip_ms`, `speedup`) so third parties can audit Median,
//     [P25, P75] quartiles, IQR, and P0-Boost `Min Ratio` (`base_min / dip_min`) offline!
// ============================================================================

#include <vulkan/vulkan.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define VK_CHECK(call)                                                        \
    do {                                                                      \
        VkResult res_ = (call);                                               \
        if (res_ != VK_SUCCESS) {                                             \
            std::fprintf(stderr, "Vulkan error %d at line %d\n", (int)res_,   \
                         __LINE__);                                           \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

struct PushConstants {
    uint32_t count;
    uint32_t mode;
    uint32_t iters;
    float eps2;
};

struct TrialRecord {
    std::string gpu_name;
    std::string gpu_type;
    std::string workload;
    uint32_t elements;
    uint32_t iters;
    uint32_t trial_idx;
    double base_ms;
    double dip_ms;
    double ratio;
};

static std::vector<uint32_t> load_spv(const char* path) {
    std::ifstream f(path, std::ios::ate | std::ios::binary);
    if (!f.is_open()) {
        std::fprintf(stderr, "Failed to open SPIR-V file: %s\n", path);
        std::exit(1);
    }
    size_t sz = static_cast<size_t>(f.tellg());
    std::vector<uint32_t> buf(sz / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    return buf;
}

static uint32_t find_mem_type(VkPhysicalDevice pdev, uint32_t type_bits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & props) == props)) {
            return i;
        }
    }
    std::fprintf(stderr, "Failed to find requested Vulkan memory type.\n");
    std::exit(1);
}

static void create_buffer(VkDevice dev, VkPhysicalDevice pdev, VkDeviceSize size,
                          VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                          VkBuffer& buf, VkDeviceMemory& mem) {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &buf));

    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, buf, &mr);

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem_type(pdev, mr.memoryTypeBits, props);
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &mem));
    VK_CHECK(vkBindBufferMemory(dev, buf, mem, 0));
}

static void benchmark_device(VkPhysicalDevice pdev, const std::vector<uint32_t>& spv,
                             bool is_igpu_scale, std::vector<TrialRecord>& all_records,
                             std::string& json_summary, bool first_dev) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(pdev, &props);
    const double ns_per_tick = static_cast<double>(props.limits.timestampPeriod);

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qf_count, qfs.data());

    uint32_t compute_qf = 0;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qfs[i].timestampValidBits > 0) {
            compute_qf = i;
            break;
        }
    }

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    dqci.queueFamilyIndex = compute_qf;
    dqci.queueCount = 1;
    dqci.pQueuePriorities = &q_prio;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &dqci;
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pdev, &dci, nullptr, &dev));

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, compute_qf, 0, &queue);

    // Discrete GPU: 16,777,216 vec4 (256 MB SSBO, x64 steps = 1.074G ops)
    // Integrated GPU: 4,194,304 vec4 (64 MB SSBO, x16 steps = 67.11M ops to avoid WDDM 2s TDR timeout)
    const uint32_t N = is_igpu_scale ? (4u * 1024u * 1024u) : (16u * 1024u * 1024u);
    const uint32_t ITERS = is_igpu_scale ? 16u : 64u;
    const uint32_t N_E8 = is_igpu_scale ? (1u * 1024u * 1024u) : N;
    const VkDeviceSize BYTES = static_cast<VkDeviceSize>(N) * sizeof(float) * 4u;

    VkBuffer stage_in, stage_out, dev_in, dev_out;
    VkDeviceMemory mem_stage_in, mem_stage_out, mem_dev_in, mem_dev_out;

    create_buffer(dev, pdev, BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                  stage_in, mem_stage_in);
    create_buffer(dev, pdev, BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                  stage_out, mem_stage_out);
    create_buffer(dev, pdev, BYTES,
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, dev_in, mem_dev_in);
    create_buffer(dev, pdev, BYTES,
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, dev_out, mem_dev_out);

    VkDescriptorSetLayoutBinding binds[2]{};
    binds[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    binds[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 2;
    dslci.pBindings = binds;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout playout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &playout));

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size() * 4;
    smci.pCode = spv.data();
    VkShaderModule smod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &smod));

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = smod;
    cpci.stage.pName = "main";
    cpci.layout = playout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline));

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));

    VkDescriptorBufferInfo dbi[2] = {{dev_in, 0, BYTES}, {dev_out, 0, BYTES}};
    VkWriteDescriptorSet wds[2]{};
    for (int i = 0; i < 2; ++i) {
        wds[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds[i].dstSet = dset;
        wds[i].dstBinding = static_cast<uint32_t>(i);
        wds[i].descriptorCount = 1;
        wds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wds[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(dev, 2, wds, 0, nullptr);

    VkCommandPoolCreateInfo cmdpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cmdpci.queueFamilyIndex = compute_qf;
    cmdpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cmdpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cmdpci, nullptr, &cmdpool));

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmdpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    const uint32_t MAX_TRIALS = 32;
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = MAX_TRIALS * 4u;
    VkQueryPool qpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qpool));

    auto upload_inputs = [&](float null_prob) {
        float* ptr = nullptr;
        VK_CHECK(vkMapMemory(dev, mem_stage_in, 0, BYTES, 0, reinterpret_cast<void**>(&ptr)));
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        std::uniform_real_distribution<float> uval(0.6f, 2.0f);
        for (uint32_t i = 0; i < N; ++i) {
            float p = u01(rng);
            if (p < null_prob * 0.5f) {
                float a = uval(rng), b = uval(rng);
                ptr[4 * i + 0] = a; ptr[4 * i + 1] = b; ptr[4 * i + 2] = a; ptr[4 * i + 3] = b + 1e-5f;
            } else if (p < null_prob) {
                float a = uval(rng);
                ptr[4 * i + 0] = a; ptr[4 * i + 1] = 0.0f; ptr[4 * i + 2] = std::sqrt(a * a - 2e-4f); ptr[4 * i + 3] = 0.0f;
            } else {
                float sgn = (i & 1u) ? 1.0f : -1.0f;
                ptr[4 * i + 0] = (sgn > 0) ? uval(rng) : 0.2f;
                ptr[4 * i + 1] = 0.3f;
                ptr[4 * i + 2] = (sgn > 0) ? 0.2f : uval(rng);
                ptr[4 * i + 3] = 0.4f;
            }
        }
        vkUnmapMemory(dev, mem_stage_in);

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        VkBufferCopy cp{0, 0, BYTES};
        vkCmdCopyBuffer(cmd, stage_in, dev_in, 1, &cp);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
    };

    struct DistStats {
        double med, p25, p75, iqr, min_v, max_v;
    };
    struct PairStats {
        DistStats base;
        DistStats dip;
        DistStats ratio;
        double min_ratio;
        uint32_t nan_count;
    };

    auto calc_dist = [](std::vector<double> v) -> DistStats {
        std::sort(v.begin(), v.end());
        size_t n = v.size();
        double p25 = v[n / 4u];
        double med = v[n / 2u];
        double p75 = v[(3u * n) / 4u];
        return {med, p25, p75, p75 - p25, v.front(), v.back()};
    };

    auto run_interleaved_pair = [&](const char* wname, uint32_t count_elems, uint32_t mode_base,
                                    uint32_t mode_dip, uint32_t iters, uint32_t warmups = 24u,
                                    uint32_t trials = 25u) -> PairStats {
        PushConstants pc_base{count_elems, mode_base, iters, 1e-10f};
        PushConstants pc_dip{count_elems, mode_dip, iters, 1e-10f};
        uint32_t groups = (count_elems + 255u) / 256u;

        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdResetQueryPool(cmd, qpool, 0, trials * 4u);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0, nullptr);

        for (uint32_t w = 0; w < warmups; ++w) {
            const auto& pw = (w & 1u) ? pc_dip : pc_base;
            vkCmdPushConstants(cmd, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pw), &pw);
            vkCmdDispatch(cmd, groups, 1, 1);
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }

        for (uint32_t t = 0; t < trials; ++t) {
            vkCmdPushConstants(cmd, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_base), &pc_base);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 4u * t + 0u);
            vkCmdDispatch(cmd, groups, 1, 1);
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 4u * t + 1u);

            vkCmdPushConstants(cmd, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_dip), &pc_dip);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 4u * t + 2u);
            vkCmdDispatch(cmd, groups, 1, 1);
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 4u * t + 3u);
        }
        VK_CHECK(vkEndCommandBuffer(cmd));

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));

        std::vector<uint64_t> ts(trials * 4u, 0);
        VK_CHECK(vkGetQueryPoolResults(dev, qpool, 0, trials * 4u, ts.size() * sizeof(uint64_t),
                                       ts.data(), sizeof(uint64_t),
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));

        const char* dev_type_str = is_igpu_scale ? "integrated_igpu" : "discrete_dgpu";
        std::vector<double> tb(trials), td(trials), tr(trials);
        for (uint32_t t = 0; t < trials; ++t) {
            tb[t] = static_cast<double>(ts[4u * t + 1u] - ts[4u * t + 0u]) * ns_per_tick * 1e-6;
            td[t] = static_cast<double>(ts[4u * t + 3u] - ts[4u * t + 2u]) * ns_per_tick * 1e-6;
            tr[t] = tb[t] / td[t];
            all_records.push_back({props.deviceName, dev_type_str, wname, count_elems, iters, t, tb[t], td[t], tr[t]});
        }

        VkDeviceSize copy_bytes = static_cast<VkDeviceSize>(count_elems) * sizeof(float) * 4u;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        VkBufferCopy cp{0, 0, copy_bytes};
        vkCmdCopyBuffer(cmd, dev_out, stage_out, 1, &cp);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));

        float* out_ptr = nullptr;
        VK_CHECK(vkMapMemory(dev, mem_stage_out, 0, copy_bytes, 0, reinterpret_cast<void**>(&out_ptr)));
        uint32_t nans = 0;
        for (uint32_t i = 0; i < count_elems * 4u; ++i) {
            if (!std::isfinite(out_ptr[i])) ++nans;
        }
        vkUnmapMemory(dev, mem_stage_out);

        DistStats sb = calc_dist(tb);
        DistStats sd = calc_dist(td);
        DistStats sr = calc_dist(tr);
        return {sb, sd, sr, sb.min_v / sd.min_v, nans};
    };

    const double total_ops_g = static_cast<double>(N) * static_cast<double>(ITERS) * 1e-9;
    std::printf("\n====================================================================================================\n");
    std::printf("  VULKAN GPU COMPUTE BENCHMARK — %s (Vulkan %u.%u.%u, tick = %.2f ns)\n",
                props.deviceName, VK_API_VERSION_MAJOR(props.apiVersion),
                VK_API_VERSION_MINOR(props.apiVersion), VK_API_VERSION_PATCH(props.apiVersion), ns_per_tick);
    std::printf("  Scale: %u vec4 threads (%.1f MB SSBO) x %u steps = %.3f Gops/dispatch (25 Interleaved Trials)\n",
                N, static_cast<double>(BYTES) / (1024.0 * 1024.0), ITERS, total_ops_g);
    std::printf("====================================================================================================\n");

    if (!first_dev) json_summary += ",\n";
    char dev_hdr[512];
    std::snprintf(dev_hdr, sizeof(dev_hdr),
                  "  {\n    \"device\": \"%s\",\n    \"device_type\": \"%s\",\n"
                  "    \"ssbo_mb\": %.1f,\n    \"vec4_threads\": %u,\n    \"iters\": %u,\n    \"e8_vectors\": %u,\n    \"workloads\": [\n",
                  props.deviceName, is_igpu_scale ? "integrated_igpu" : "discrete_dgpu",
                  static_cast<double>(BYTES) / (1024.0 * 1024.0), N, ITERS, N_E8);
    json_summary += dev_hdr;
    bool first_w = true;
    auto append_json = [&](const char* wn, uint32_t elems, uint32_t its, const PairStats& p) {
        if (!first_w) json_summary += ",\n";
        first_w = false;
        char buf[640];
        std::snprintf(buf, sizeof(buf),
                      "      {\"workload\": \"%s\", \"elements\": %u, \"iters\": %u, \"base_med_ms\": %.4f, \"dip_med_ms\": %.4f, "
                      "\"speedup_med\": %.4f, \"speedup_p25\": %.4f, \"speedup_p75\": %.4f, "
                      "\"speedup_iqr\": %.4f, \"min_ratio\": %.4f, \"nans\": %u}",
                      wn, elems, its, p.base.med, p.dip.med, p.ratio.med, p.ratio.p25, p.ratio.p75,
                      p.ratio.iqr, p.min_ratio, p.nan_count);
        json_summary += buf;
    };

    std::printf("[1A] Light-Cone Inv vs. Predicated Simple `if (|N|<eps)` (`CSEL`):\n");
    for (int pct : {0, 25, 50}) {
        char wn[64];
        std::snprintf(wn, sizeof(wn), "1A_simple_if_null_%dpct", pct);
        upload_inputs(pct * 0.01f);
        auto pr = run_interleaved_pair(wn, N, 1u, 0u, ITERS, 24u, 25u);
        append_json(wn, N, ITERS, pr);
        std::printf("  Null %2d%% | Base: %6.3f ms | Dip: %6.3f ms | Paired Med: %.2fx [P25-P75: %.2f-%.2fx, IQR %.2f] | MinRatio: %.2fx | NaNs: %u\n",
                    pct, pr.base.med, pr.dip.med, pr.ratio.med, pr.ratio.p25, pr.ratio.p75, pr.ratio.iqr, pr.min_ratio, pr.nan_count);
    }

    std::printf("\n[1B] Light-Cone Inv vs. Multi-Regime SFU Guard (`atan`/`sqrt`):\n");
    for (int pct : {0, 5, 25, 50}) {
        char wn[64];
        std::snprintf(wn, sizeof(wn), "1B_sfu_guard_null_%dpct", pct);
        upload_inputs(pct * 0.01f);
        auto pr = run_interleaved_pair(wn, N, 8u, 0u, ITERS, 24u, 25u);
        append_json(wn, N, ITERS, pr);
        std::printf("  Null %2d%% | Base: %6.3f ms | Dip: %6.3f ms | Paired Med: %.2fx [P25-P75: %.2f-%.2fx, IQR %.2f] | MinRatio: %.2fx | NaNs: %u\n",
                    pct, pr.base.med, pr.dip.med, pr.ratio.med, pr.ratio.p25, pr.ratio.p75, pr.ratio.iqr, pr.min_ratio, pr.nan_count);
    }

    upload_inputs(0.0f);
    auto pr_rot = run_interleaved_pair("2_skeletal_rotor_blend", N, 2u, 3u, ITERS, 24u, 25u);
    append_json("2_skeletal_rotor_blend", N, ITERS, pr_rot);
    std::printf("\n[2] 3D Skeletal Rotor Blend (SFU SLERP vs. Zero-Trig + 2x Newton Polish):\n");
    std::printf("  SLERP: %6.3f ms | Dipolar: %6.3f ms (%.2f Gblend/s) | Paired Med: %.2fx [P25-P75: %.2f-%.2fx, IQR %.2f] | MinRatio: %.2fx | NaNs: %u\n",
                pr_rot.base.med, pr_rot.dip.med, (total_ops_g * 1e3) / pr_rot.dip.med,
                pr_rot.ratio.med, pr_rot.ratio.p25, pr_rot.ratio.p75, pr_rot.ratio.iqr, pr_rot.min_ratio, pr_rot.nan_count);

    auto pr_6dof = run_interleaved_pair("3_planetary_6dof_birotor", N, 6u, 7u, ITERS, 24u, 25u);
    append_json("3_planetary_6dof_birotor", N, ITERS, pr_6dof);
    std::printf("\n[3] Planetary 6DoF Pose Encoding (Trig+Sqrt Dual Quat vs. Zero-Trig S3xS3 Bi-Rotor):\n");
    std::printf("  DualQuat: %6.3f ms | Dipolar: %6.3f ms (%.2f Gpose/s) | Paired Med: %.2fx [P25-P75: %.2f-%.2fx, IQR %.2f] | MinRatio: %.2fx | NaNs: %u\n",
                pr_6dof.base.med, pr_6dof.dip.med, (total_ops_g * 1e3) / pr_6dof.dip.med,
                pr_6dof.ratio.med, pr_6dof.ratio.p25, pr_6dof.ratio.p75, pr_6dof.ratio.iqr, pr_6dof.min_ratio, pr_6dof.nan_count);

    // [4] 8D E8 Lattice Quantization (iters = 1u: single-pass quantization over N_E8 8D vectors)
    auto pr_e8 = run_interleaved_pair("4_e8_lattice_quantization", N_E8, 4u, 5u, 1u, 24u, 25u);
    append_json("4_e8_lattice_quantization", N_E8, 1u, pr_e8);
    std::printf("\n[4] 8D E8 Lattice Quantization (%u 8D vectors, 1 pass per vector):\n", N_E8);
    std::printf("  240-Root: %6.3f ms | O(8) E8: %6.3f ms (%.2f Gvec/s) | Paired Med: %.2fx [P25-P75: %.2f-%.2fx, IQR %.2f] | MinRatio: %.2fx | NaNs: %u\n",
                pr_e8.base.med, pr_e8.dip.med, (static_cast<double>(N_E8) * 1e-6) / pr_e8.dip.med,
                pr_e8.ratio.med, pr_e8.ratio.p25, pr_e8.ratio.p75, pr_e8.ratio.iqr, pr_e8.min_ratio, pr_e8.nan_count);

    json_summary += "\n    ]\n  }";

    vkDestroyQueryPool(dev, qpool, nullptr);
    vkDestroyCommandPool(dev, cmdpool, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr);
    vkDestroyPipeline(dev, pipeline, nullptr);
    vkDestroyShaderModule(dev, smod, nullptr);
    vkDestroyPipelineLayout(dev, playout, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroyBuffer(dev, stage_in, nullptr);
    vkFreeMemory(dev, mem_stage_in, nullptr);
    vkDestroyBuffer(dev, stage_out, nullptr);
    vkFreeMemory(dev, mem_stage_out, nullptr);
    vkDestroyBuffer(dev, dev_in, nullptr);
    vkFreeMemory(dev, mem_dev_in, nullptr);
    vkDestroyBuffer(dev, dev_out, nullptr);
    vkFreeMemory(dev, mem_dev_out, nullptr);
    vkDestroyDevice(dev, nullptr);
}

int main(int argc, char** argv) {
    const char* spv_path = "benchmarks/dipolar_vulkan_bench.spv";
    const char* csv_path = nullptr;
    const char* json_path = nullptr;
    bool all_devices = false;
    bool lock_clocks = false;
    int target_dev = -1;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--all-devices") == 0) all_devices = true;
        else if (std::strcmp(argv[i], "--lock-clocks") == 0) lock_clocks = true;
        else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) target_dev = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--export-csv") == 0 && i + 1 < argc) csv_path = argv[++i];
        else if (std::strcmp(argv[i], "--export-json") == 0 && i + 1 < argc) json_path = argv[++i];
        else if (argv[i][0] != '-') spv_path = argv[i];
    }

    bool clocks_locked = false;
    if (lock_clocks) {
        int rc = std::system("nvidia-smi -lgc 2550,2550 >nul 2>&1");
        if (rc == 0) {
            clocks_locked = true;
            std::printf("[INFO] Locked NVIDIA GPU clocks to 2550 MHz via `nvidia-smi -lgc`.\n");
        } else {
            std::printf("[INFO] `nvidia-smi -lgc` requires Administrator privileges (rc=%d); falling back cleanly to interleaved single-command-buffer pairing.\n", rc);
        }
    }

    auto spv = load_spv(spv_path);

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "DipolarVulkanComputeBench";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));

    uint32_t dev_count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &dev_count, nullptr));
    std::vector<VkPhysicalDevice> pdevs(dev_count);
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &dev_count, pdevs.data()));

    std::vector<TrialRecord> all_records;
    std::string json_summary = "{\n  \"clocks_locked\": " + std::string(clocks_locked ? "true" : "false") + ",\n  \"devices\": [\n";

    if (all_devices) {
        for (uint32_t idx = 0; idx < dev_count; ++idx) {
            VkPhysicalDeviceProperties pr{};
            vkGetPhysicalDeviceProperties(pdevs[idx], &pr);
            bool is_igpu = (pr.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
            benchmark_device(pdevs[idx], spv, is_igpu, all_records, json_summary, idx == 0);
        }
    } else {
        VkPhysicalDevice chosen = pdevs[0];
        if (target_dev >= 0 && static_cast<uint32_t>(target_dev) < dev_count) {
            chosen = pdevs[target_dev];
        } else {
            for (auto d : pdevs) {
                VkPhysicalDeviceProperties pr{};
                vkGetPhysicalDeviceProperties(d, &pr);
                if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                    chosen = d;
                    break;
                }
            }
        }
        VkPhysicalDeviceProperties pr{};
        vkGetPhysicalDeviceProperties(chosen, &pr);
        bool is_igpu = (pr.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
        benchmark_device(chosen, spv, is_igpu, all_records, json_summary, true);
    }

    json_summary += "\n  ]\n}\n";

    if (csv_path) {
        std::ofstream cf(csv_path);
        cf << "gpu_device,gpu_type,workload,elements,iters,trial,baseline_ms,dipolar_ms,paired_speedup\n";
        for (const auto& r : all_records) {
            cf << "\"" << r.gpu_name << "\"," << r.gpu_type << "," << r.workload << ","
               << r.elements << "," << r.iters << "," << r.trial_idx << ","
               << r.base_ms << "," << r.dip_ms << "," << r.ratio << "\n";
        }
        std::printf("\n[EXPORT] Wrote %zu raw trial rows to %s\n", all_records.size(), csv_path);
    }
    if (json_path) {
        std::ofstream jf(json_path);
        jf << json_summary;
        std::printf("[EXPORT] Wrote summary JSON to %s\n", json_path);
    }

    if (clocks_locked) {
        (void)std::system("nvidia-smi -rgc >nul 2>&1");
        std::printf("[INFO] Restored default NVIDIA DVFS clocks (`nvidia-smi -rgc`).\n");
    }

    vkDestroyInstance(instance, nullptr);
    return 0;
}
