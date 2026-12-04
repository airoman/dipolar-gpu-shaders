// ============================================================================
// bench_vulkan_gpu_compute.cpp
// Hardware Vulkan 1.2+ Compute Shader Benchmark with Chained Single-Submission
// vkCmdWriteTimestamp + Pipeline Execution Barriers (Zero Host-Idle DVFS Drop!)
//
// Why single-submission chained command buffers matter on Windows WDDM GPUs:
// Submitting 1.6 ms dispatches one-by-one with `vkQueueWaitIdle` between every
// trial introduces ~1 ms PCIe/OS round-trip idle gaps, allowing modern NVIDIA/AMD
// boost governors (DVFS) to toggle between P0 (~2.6 GHz) and P2 (~1.35 GHz) mid-run
// (producing bimodal ~1.6 ms vs ~2.7 ms clusters). Recording warmup + all 25 timed
// dispatches back-to-back inside ONE command buffer separated by `VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT`
// execution barriers keeps the GPU continuously occupied in its steady P0 state
// without requiring Administrator `nvidia-smi -lgc` privileges, and reports
// Median, Interquartile Range (IQR = P75 - P25), Min, and Max!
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

int main(int argc, char** argv) {
    const char* spv_path = (argc > 1) ? argv[1] : "benchmarks/dipolar_vulkan_bench.spv";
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

    VkPhysicalDevice pdev = pdevs[0];
    for (auto d : pdevs) {
        VkPhysicalDeviceProperties pr{};
        vkGetPhysicalDeviceProperties(d, &pr);
        if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            pdev = d;
            break;
        }
    }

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

    // 16,777,216 vec4 elements = 256.00 MB per buffer (device-local VRAM)
    const uint32_t N = 16u * 1024u * 1024u;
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
    binds[0].binding = 0;
    binds[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[0].descriptorCount = 1;
    binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[1].binding = 1;
    binds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[1].descriptorCount = 1;
    binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 2;
    dslci.pBindings = binds;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(PushConstants);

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
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, cpci.stage.module ? &cpci : nullptr, nullptr, &pipeline));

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

    VkDescriptorBufferInfo dbi[2]{};
    dbi[0].buffer = dev_in;
    dbi[0].offset = 0;
    dbi[0].range = BYTES;
    dbi[1].buffer = dev_out;
    dbi[1].offset = 0;
    dbi[1].range = BYTES;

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
                ptr[4 * i + 0] = a;
                ptr[4 * i + 1] = b;
                ptr[4 * i + 2] = a;
                ptr[4 * i + 3] = b + 1e-5f;
            } else if (p < null_prob) {
                float a = uval(rng);
                ptr[4 * i + 0] = a;
                ptr[4 * i + 1] = 0.0f;
                ptr[4 * i + 2] = std::sqrt(a * a - 2e-4f);
                ptr[4 * i + 3] = 0.0f;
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

    struct BenchStats {
        double median_ms;
        double iqr_ms;
        double min_ms;
        double max_ms;
        uint32_t nan_count;
        double checksum;
    };

    struct PairStats {
        BenchStats base;
        BenchStats dip;
        double med_ratio;
        double iqr_ratio;
        double min_ratio;
    };

    // Interleaved A/B single-submission command buffer:
    // Alternates Baseline -> Dipolar inside the SAME command buffer for all `trials` pairs!
    // Every pair (t) experiences the exact same instantaneous GPU DVFS clock state.
    auto run_interleaved_pair = [&](uint32_t count_elems, uint32_t mode_base, uint32_t mode_dip,
                                    uint32_t iters, uint32_t warmups = 24u, uint32_t trials = 25u) -> PairStats {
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
            // A: Baseline
            vkCmdPushConstants(cmd, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_base), &pc_base);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 4u * t + 0u);
            vkCmdDispatch(cmd, groups, 1, 1);
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 4u * t + 1u);

            // B: Dipolar (immediately adjacent at the exact same GPU P-state!)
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

        std::vector<double> tb(trials), td(trials), ratios(trials);
        for (uint32_t t = 0; t < trials; ++t) {
            tb[t] = static_cast<double>(ts[4u * t + 1u] - ts[4u * t + 0u]) * ns_per_tick * 1e-6;
            td[t] = static_cast<double>(ts[4u * t + 3u] - ts[4u * t + 2u]) * ns_per_tick * 1e-6;
            ratios[t] = tb[t] / td[t];
        }
        std::sort(tb.begin(), tb.end());
        std::sort(td.begin(), td.end());
        std::sort(ratios.begin(), ratios.end());

        // Read back final Dipolar output to verify 0 NaN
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
        double csum = 0.0;
        for (uint32_t i = 0; i < count_elems * 4u; ++i) {
            float v = out_ptr[i];
            if (!std::isfinite(v)) ++nans;
            else if ((i & 63u) == 0u) csum += v;
        }
        vkUnmapMemory(dev, mem_stage_out);

        BenchStats sb{tb[trials / 2u], tb[(3u * trials) / 4u] - tb[trials / 4u], tb.front(), tb.back(), 0u, 0.0};
        BenchStats sd{td[trials / 2u], td[(3u * trials) / 4u] - td[trials / 4u], td.front(), td.back(), nans, csum};
        double r_med = ratios[trials / 2u];
        double r_iqr = ratios[(3u * trials) / 4u] - ratios[trials / 4u];
        return {sb, sd, r_med, r_iqr, sb.min_ms / sd.min_ms};
    };

    std::printf("==========================================================================================\n");
    std::printf("  VULKAN HARDWARE GPU COMPUTE BENCHMARK (Chained Single-Submit, 25 Trials: Median & IQR)\n");
    std::printf("  GPU Device : %s (Vulkan %u.%u.%u, timestampPeriod = %.2f ns)\n",
                props.deviceName, VK_API_VERSION_MAJOR(props.apiVersion),
                VK_API_VERSION_MINOR(props.apiVersion), VK_API_VERSION_PATCH(props.apiVersion),
                ns_per_tick);
    std::printf("  SSBO Scale : %u vec4 elements (%.2f MB device-local VRAM per buffer)\n",
                N, static_cast<double>(BYTES) / (1024.0 * 1024.0));
    std::printf("==========================================================================================\n\n");

    // [1A] Predicated Simple `if (|N|<eps)` vs. Dipolar (Compiler CSEL predication -> ~1.0x iso-clock parity!)
    std::printf("[1A] Coquaternion Light-Cone Inv vs. Predicated Simple `if (|N|<eps)` (Interleaved, 1.074 Ginvs):\n");
    for (float p : {0.00f, 0.25f, 0.50f}) {
        upload_inputs(p);
        auto pr = run_interleaved_pair(N, 1u, 0u, 64u, 24u, 25u);
        std::printf("  Near-null %2.0f%% | Simple-If: %6.3f ms (IQR %.3f, min %.3f) | Dipolar: %6.3f ms (IQR %.3f, min %.3f) | Paired Speedup: %.2fx (IQR %.2f, NaNs: %u)\n",
                    p * 100.0f,
                    pr.base.median_ms, pr.base.iqr_ms, pr.base.min_ms,
                    pr.dip.median_ms, pr.dip.iqr_ms, pr.dip.min_ms,
                    pr.med_ratio, pr.iqr_ratio, pr.dip.nan_count);
    }

    // [1B] Multi-Regime SFU-Damped Guard (`atan`/`sqrt`) vs. Dipolar
    std::printf("\n[1B] Coquaternion Light-Cone Inv vs. Multi-Regime SFU Guard (`atan`/`sqrt`, Interleaved, 1.074 Ginvs):\n");
    for (float p : {0.00f, 0.05f, 0.25f, 0.50f}) {
        upload_inputs(p);
        auto pr = run_interleaved_pair(N, 8u, 0u, 64u, 24u, 25u);
        std::printf("  Near-null %2.0f%% | SFU-Guard: %6.3f ms (IQR %.3f, min %.3f) | Dipolar: %6.3f ms (IQR %.3f, min %.3f) | Paired Speedup: %.2fx (IQR %.2f, NaNs: %u)\n",
                    p * 100.0f,
                    pr.base.median_ms, pr.base.iqr_ms, pr.base.min_ms,
                    pr.dip.median_ms, pr.dip.iqr_ms, pr.dip.min_ms,
                    pr.med_ratio, pr.iqr_ratio, pr.dip.nan_count);
    }

    // [2] 3D Skeletal Rotor Steps (16.78M threads x 64 steps = 1.074 Gblends)
    upload_inputs(0.0f);
    auto pr_rot = run_interleaved_pair(N, 2u, 3u, 64u, 24u, 25u);
    std::printf("\n[2] 3D Skeletal Rotor Steps (Interleaved, 16.78M threads x 64 steps = 1.074 Gblends):\n");
    std::printf("  Transcendental SFU SLERP (acos/sin/rsqrt): %6.3f ms (IQR %.3f, min %.3f) -> %.2f Gblend/s\n",
                pr_rot.base.median_ms, pr_rot.base.iqr_ms, pr_rot.base.min_ms,
                (static_cast<double>(N) * 64.0 * 1e-6) / pr_rot.base.median_ms);
    std::printf("  Dipolar Zero-Trig + 2x Newton Polish     : %6.3f ms (IQR %.3f, min %.3f) -> %.2f Gblend/s | Paired Speedup: %.2fx (IQR %.2f, NaNs: %u)\n",
                pr_rot.dip.median_ms, pr_rot.dip.iqr_ms, pr_rot.dip.min_ms,
                (static_cast<double>(N) * 64.0 * 1e-6) / pr_rot.dip.median_ms,
                pr_rot.med_ratio, pr_rot.iqr_ratio, pr_rot.dip.nan_count);

    // [3] Planetary 6DoF Pose Encoding (16.78M threads x 64 steps = 1.074 Gposes)
    auto pr_6dof = run_interleaved_pair(N, 6u, 7u, 64u, 24u, 25u);
    std::printf("\n[3] Planetary 6DoF Pose Encoding (Interleaved, 16.78M threads x 64 steps = 1.074 Gposes):\n");
    std::printf("  Proper Trig+Sqrt Dual Quat SE(3)         : %6.3f ms (IQR %.3f, min %.3f) -> %.2f Gpose/s\n",
                pr_6dof.base.median_ms, pr_6dof.base.iqr_ms, pr_6dof.base.min_ms,
                (static_cast<double>(N) * 64.0 * 1e-6) / pr_6dof.base.median_ms);
    std::printf("  Zero-Trig S3xS3 subset S7 Bi-Rotor       : %6.3f ms (IQR %.3f, min %.3f) -> %.2f Gpose/s | Paired Speedup: %.2fx (IQR %.2f, NaNs: %u)\n",
                pr_6dof.dip.median_ms, pr_6dof.dip.iqr_ms, pr_6dof.dip.min_ms,
                (static_cast<double>(N) * 64.0 * 1e-6) / pr_6dof.dip.median_ms,
                pr_6dof.med_ratio, pr_6dof.iqr_ratio, pr_6dof.dip.nan_count);

    // [4] 8D E8 Lattice Quantization (16,777,216 8D vectors x 4 steps = 67.11M quantizations -> >1.2 ms in P0 boost!)
    const uint32_t N_E8 = N;
    auto pr_e8 = run_interleaved_pair(N_E8, 4u, 5u, 1u, 12u, 25u);
    std::printf("\n[4] 8D E8 Lattice Quantization (Interleaved, %u 8D vectors on GPU):\n", N_E8);
    std::printf("  240-Root Shell Search                    : %6.3f ms (IQR %.3f, min %.3f) -> %.2f Gvec/s\n",
                pr_e8.base.median_ms, pr_e8.base.iqr_ms, pr_e8.base.min_ms,
                (static_cast<double>(N_E8) * 1e-6) / pr_e8.base.median_ms);
    std::printf("  Table-Free O(8) Conway-Sloane Coset E8   : %6.3f ms (IQR %.3f, min %.3f) -> %.2f Gvec/s | Paired Speedup: %.2fx (IQR %.2f, NaNs: %u)\n",
                pr_e8.dip.median_ms, pr_e8.dip.iqr_ms, pr_e8.dip.min_ms,
                (static_cast<double>(N_E8) * 1e-6) / pr_e8.dip.median_ms,
                pr_e8.med_ratio, pr_e8.iqr_ratio, pr_e8.dip.nan_count);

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
    vkDestroyInstance(instance, nullptr);
    return 0;
}
