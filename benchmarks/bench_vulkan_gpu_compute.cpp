// ============================================================================
// bench_vulkan_gpu_compute.cpp
// Hardware Vulkan 1.2+ Compute Shader Benchmark with vkCmdWriteTimestamp
// Measures physical SIMT GPU device execution time (excluding PCIe upload)
// across 16,777,216 vec4 elements (268.4 MB SSBO footprint) on discrete GPUs:
//   [1] Coquaternion Light-Cone Inversion (0% clean vs. 50% mixed warp-divergent)
//   [2] 3D Rotor Blending (Transcendental SFU SLERP vs. Zero-Trig Dipolar Polish)
//   [3] 8D E8 Vector Quantization (240-Root Shell Search vs. O(8) Conway-Sloane)
//
// Build (Windows MinGW/GCC + Vulkan SDK):
//   glslangValidator -V benchmarks/dipolar_vulkan_bench.comp -o benchmarks/dipolar_vulkan_bench.spv
//   g++ -std=c++17 -O3 benchmarks/bench_vulkan_gpu_compute.cpp -IE:/VulkanSDK/1.4.341.1/Include -LE:/VulkanSDK/1.4.341.1/Lib -lvulkan-1 -o bench_vulkan_gpu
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

    // Prefer discrete GPU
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

    // 16,777,216 vec4 elements = 268.44 MB per buffer (device-local VRAM)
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

    // Descriptor layout & pipeline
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

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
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
                // Near-light-cone without producing subnormal denormals: N ~ 2e-5
                float a = uval(rng), b = uval(rng);
                ptr[4 * i + 0] = a;
                ptr[4 * i + 1] = b;
                ptr[4 * i + 2] = a;
                ptr[4 * i + 3] = b + 1e-5f;
            } else if (p < null_prob) {
                // Near-singular transition zone |N| < 1e-3 (triggers SFU branch inside warp)
                float a = uval(rng);
                ptr[4 * i + 0] = a;
                ptr[4 * i + 1] = 0.0f;
                ptr[4 * i + 2] = std::sqrt(a * a - 2e-4f);
                ptr[4 * i + 3] = 0.0f;
            } else {
                // Clean positive/negative hyperbolic elements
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
        double mean_ms;
        double sd_ms;
        uint32_t nan_count;
        double checksum;
    };

    auto run_kernel = [&](uint32_t count_elems, uint32_t mode, uint32_t iters, int warmups = 12, int trials = 25) -> BenchStats {
        PushConstants pc{count_elems, mode, iters, 1e-10f};
        uint32_t groups = (count_elems + 255u) / 256u;
        std::vector<double> times;
        times.reserve(trials);

        for (int t = -warmups; t < trials; ++t) {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            vkCmdResetQueryPool(cmd, qpool, 0, 2);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0, nullptr);
            vkCmdPushConstants(cmd, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 0);
            vkCmdDispatch(cmd, groups, 1, 1);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1);
            VK_CHECK(vkEndCommandBuffer(cmd));

            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
            VK_CHECK(vkQueueWaitIdle(queue));

            if (t >= 0) {
                uint64_t ts[2]{};
                VK_CHECK(vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
                double ms = static_cast<double>(ts[1] - ts[0]) * ns_per_tick * 1e-6;
                times.push_back(ms);
            }
        }

        // Read back output to audit 0 NaN and prevent dead-code optimization
        VkDeviceSize copy_bytes = static_cast<VkDeviceSize>(count_elems) * sizeof(float) * 4u;
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        VkBufferCopy cp{0, 0, copy_bytes};
        vkCmdCopyBuffer(cmd, dev_out, stage_out, 1, &cp);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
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

        std::sort(times.begin(), times.end());
        double med = times[times.size() / 2];
        double mean = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
        double sq = 0.0;
        for (double x : times) sq += (x - mean) * (x - mean);
        double sd = std::sqrt(sq / (times.size() - 1));
        return {med, mean, sd, nans, csum};
    };

    std::printf("==================================================================================\n");
    std::printf("  VULKAN HARDWARE GPU COMPUTE BENCHMARK (vkCmdWriteTimestamp, 25-Trial Medians)\n");
    std::printf("  GPU Device : %s (Vulkan %u.%u.%u, timestampPeriod = %.2f ns)\n",
                props.deviceName, VK_API_VERSION_MAJOR(props.apiVersion),
                VK_API_VERSION_MINOR(props.apiVersion), VK_API_VERSION_PATCH(props.apiVersion),
                ns_per_tick);
    std::printf("  SSBO Scale : %u vec4 elements (%.2f MB device-local VRAM per buffer)\n",
                N, static_cast<double>(BYTES) / (1024.0 * 1024.0));
    std::printf("==================================================================================\n\n");

    // Pre-warm GPU to boost clock before timed suites
    upload_inputs(0.0f);
    (void)run_kernel(N, 0u, 64u, 20, 5);

    // [1] Warp Divergence Sweep on 16.78M elements x 64 inner iterations (1,073.74M ops)
    std::printf("[1] Coquaternion Light-Cone Inversion (16.78M threads x 64 steps = 1.074 Ginvs):\n");
    for (float p : {0.00f, 0.05f, 0.25f, 0.50f}) {
        upload_inputs(p);
        (void)run_kernel(N, 0u, 64u, 8, 2); // settle boost clock after host upload
        auto st_guard = run_kernel(N, 1u, 64u);
        auto st_dip   = run_kernel(N, 0u, 64u);
        std::printf("  Near-null %2.0f%% | Guarded Warp-Div: %6.3f +- %.3f ms | Dipolar Branchless: %6.3f +- %.3f ms | Speedup: %.2fx (NaNs: %u, chk=%.2e)\n",
                    p * 100.0f, st_guard.median_ms, st_guard.sd_ms, st_dip.median_ms, st_dip.sd_ms,
                    st_guard.median_ms / st_dip.median_ms, st_dip.nan_count, st_dip.checksum);
    }

    // [2] 3D Rotor Blending: Transcendental SFU SLERP vs. Dipolar Zero-Trig Polish (16.78M x 64 = 1.074 Gblends)
    upload_inputs(0.0f);
    (void)run_kernel(N, 3u, 64u, 8, 2);
    auto st_slerp = run_kernel(N, 2u, 64u);
    auto st_rotor = run_kernel(N, 3u, 64u);
    std::printf("\n[2] 3D Skeletal Rotor Steps (16.78M threads x 64 steps = 1.074 Gblends):\n");
    std::printf("  Transcendental SFU SLERP (acos/sin/rsqrt): %6.3f +- %.3f ms (%.2f Gblend/s)\n",
                st_slerp.median_ms, st_slerp.sd_ms, (static_cast<double>(N) * 64.0 * 1e-6) / st_slerp.median_ms);
    std::printf("  Dipolar Zero-Trig + 2x Newton Polish     : %6.3f +- %.3f ms (%.2f Gblend/s) -> %.2fx speedup (NaNs: %u)\n",
                st_rotor.median_ms, st_rotor.sd_ms, (static_cast<double>(N) * 64.0 * 1e-6) / st_rotor.median_ms,
                st_slerp.median_ms / st_rotor.median_ms, st_rotor.nan_count);

    // [3] Planetary 6DoF Encoding: Trig+Sqrt Dual Quat vs. Zero-Trig S3xS3 Octonion Bi-Rotor (16.78M x 64 = 1.074 Gposes)
    auto st_dq    = run_kernel(N, 6u, 64u);
    auto st_6dof  = run_kernel(N, 7u, 64u);
    std::printf("\n[3] Planetary 6DoF Pose Encoding (16.78M threads x 64 steps = 1.074 Gposes):\n");
    std::printf("  Proper Trig+Sqrt Dual Quat SE(3)         : %6.3f +- %.3f ms (%.2f Gpose/s)\n",
                st_dq.median_ms, st_dq.sd_ms, (static_cast<double>(N) * 64.0 * 1e-6) / st_dq.median_ms);
    std::printf("  Zero-Trig S3xS3 subset S7 Bi-Rotor       : %6.3f +- %.3f ms (%.2f Gpose/s) -> %.2fx speedup (NaNs: %u)\n",
                st_6dof.median_ms, st_6dof.sd_ms, (static_cast<double>(N) * 64.0 * 1e-6) / st_6dof.median_ms,
                st_dq.median_ms / st_6dof.median_ms, st_6dof.nan_count);

    // [4] 8D E8 Quantization on 4,194,304 8D vectors (exhaustive 240-root vs. O(8) Conway-Sloane)
    const uint32_t N_E8 = 4u * 1024u * 1024u;
    (void)run_kernel(N_E8, 5u, 1u, 12, 2);
    auto st_lut = run_kernel(N_E8, 4u, 1u);
    auto st_e8  = run_kernel(N_E8, 5u, 1u);
    std::printf("\n[4] 8D E8 Lattice Quantization (%u 8D vectors on GPU):\n", N_E8);
    std::printf("  240-Root Shell Search  : %6.3f +- %.3f ms (%.2f Gvec/s)\n",
                st_lut.median_ms, st_lut.sd_ms, (static_cast<double>(N_E8) * 1e-6) / st_lut.median_ms);
    std::printf("  Dipolar O(8) Coset E8  : %6.3f +- %.3f ms (%.2f Gvec/s) -> %.2fx speedup (NaNs: %u)\n",
                st_e8.median_ms, st_e8.sd_ms, (static_cast<double>(N_E8) * 1e-6) / st_e8.median_ms,
                st_lut.median_ms / st_e8.median_ms, st_e8.nan_count);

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
