// Compute-only Vulkan host for the Q5_K projection. One device per benchmark process.
#pragma once
#include <vulkan/vulkan.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

inline void vk_check(VkResult result, const char *call) {
    if (result != VK_SUCCESS) throw std::runtime_error(std::string(call)+" returned "+std::to_string(result));
}
#define VK_TRY(call) vk_check((call), #call)

struct Adreno {
    VkInstance instance{};
    VkDevice device{};
    VkPhysicalDevice physical{};
    VkQueue queue{};
    VkCommandPool commands{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    VkCommandBuffer gate_cmd{};
    VkPipeline gate_pipeline{};
    VkQueryPool timestamps{};
    uint32_t timestamp_bits{};
    float timestamp_period_ns{};
    struct HostTimes {
        double input_ms, submit_ms, wait_ms, readback_ms;
    };
    VkDescriptorSetLayout layout{};
    VkDescriptorPool descriptors{};
    VkDescriptorSet set{};
    VkPipelineLayout pipe_layout{};
    VkPipeline pipeline{};
    struct Buffer {
        VkBuffer handle{};
        VkDeviceMemory memory{};
        void *mapped{};
    };
    std::array<Buffer,3> buffers{};
    std::string name;
    bool indexed_weights=false;

    void init(const std::vector<uint32_t> &code, std::array<size_t,3> sizes, bool profile = false, size_t weight_window = 0) {
        indexed_weights=weight_window!=0;
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo = &app;
        VK_TRY(vkCreateInstance(&ci,nullptr,&instance));
        uint32_t count = 0;
        VK_TRY(vkEnumeratePhysicalDevices(instance,&count,nullptr));
        std::vector<VkPhysicalDevice> devices(count);
        VK_TRY(vkEnumeratePhysicalDevices(instance,&count,devices.data()));
        for (auto candidate : devices) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(candidate,&p);
            if (p.vendorID == 0x5143) {
                if (indexed_weights && (weight_window % p.limits.minStorageBufferOffsetAlignment ||
                    weight_window > p.limits.maxStorageBufferRange))
                    throw std::runtime_error("unsupported weight window");
                physical = candidate;
                name = p.deviceName;
                timestamp_period_ns = p.limits.timestampPeriod;
                break;
            }
        }
        if (!physical) throw std::runtime_error("Qualcomm Vulkan device unavailable");
        vkGetPhysicalDeviceQueueFamilyProperties(physical,&count,nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical,&count,families.data());
        uint32_t family = 0;
        while (family<count && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
        if (family==count) throw std::runtime_error("no compute queue");
        float priority = 1;
        VkDeviceQueueCreateInfo qc{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qc.queueFamilyIndex=family; qc.queueCount=1; qc.pQueuePriorities=&priority;
        VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dc.queueCreateInfoCount=1; dc.pQueueCreateInfos=&qc;
        VK_TRY(vkCreateDevice(physical,&dc,nullptr,&device));
        vkGetDeviceQueue(device,family,0,&queue);
        if (profile) {
            timestamp_bits = families[family].timestampValidBits;
            if (!timestamp_bits || timestamp_bits > 64 || !(timestamp_period_ns > 0))
                throw std::runtime_error("compute queue lacks usable timestamps");
            VkQueryPoolCreateInfo query{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            query.queryType = VK_QUERY_TYPE_TIMESTAMP;
            query.queryCount = 2;
            VK_TRY(vkCreateQueryPool(device,&query,nullptr,&timestamps));
        }
        VkPhysicalDeviceMemoryProperties memory;
        vkGetPhysicalDeviceMemoryProperties(physical,&memory);
        std::array<VkDescriptorSetLayoutBinding,3> bindings{};
        std::array<VkDescriptorBufferInfo,3> infos{};
        for (uint32_t i=0;i<buffers.size();++i) {
            auto &b = buffers[i];
            VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bc.size=sizes[i]; bc.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            VK_TRY(vkCreateBuffer(device,&bc,nullptr,&b.handle));
            VkMemoryRequirements req;
            vkGetBufferMemoryRequirements(device,b.handle,&req);
            VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            alloc.allocationSize=req.size;
            constexpr auto flags=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            uint32_t j=0;
            while (j<memory.memoryTypeCount &&
                   (!(req.memoryTypeBits & (1u<<j)) || (memory.memoryTypes[j].propertyFlags&flags)!=flags)) ++j;
            if (j==memory.memoryTypeCount) throw std::runtime_error("no coherent shared allocation");
            alloc.memoryTypeIndex=j;
            VK_TRY(vkAllocateMemory(device,&alloc,nullptr,&b.memory));
            VK_TRY(vkBindBufferMemory(device,b.handle,b.memory,0));
            VK_TRY(vkMapMemory(device,b.memory,0,VK_WHOLE_SIZE,0,&b.mapped));
            bindings[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
            if (i==0 && indexed_weights) bindings[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
            infos[i]={b.handle,0,i==0 && indexed_weights ? weight_window : sizes[i]};
        }
        VkDescriptorSetLayoutCreateInfo lc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        lc.bindingCount=bindings.size(); lc.pBindings=bindings.data();
        VK_TRY(vkCreateDescriptorSetLayout(device,&lc,nullptr,&layout));
        VkDescriptorPoolSize pools[]={{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,indexed_weights ? 2u : 3u},
                                      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,1}};
        VkDescriptorPoolCreateInfo pc{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pc.maxSets=1; pc.poolSizeCount=indexed_weights ? 2 : 1; pc.pPoolSizes=pools;
        VK_TRY(vkCreateDescriptorPool(device,&pc,nullptr,&descriptors));
        VkDescriptorSetAllocateInfo sa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        sa.descriptorPool=descriptors; sa.descriptorSetCount=1; sa.pSetLayouts=&layout;
        VK_TRY(vkAllocateDescriptorSets(device,&sa,&set));
        for (uint32_t i=0;i<infos.size();++i) {
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstSet=set; write.dstBinding=i; write.descriptorCount=1;
            write.descriptorType=bindings[i].descriptorType; write.pBufferInfo=&infos[i];
            vkUpdateDescriptorSets(device,1,&write,0,nullptr);
        }
        VkPushConstantRange shape{VK_SHADER_STAGE_COMPUTE_BIT,0,3*sizeof(uint32_t)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount=1; pl.pSetLayouts=&layout; pl.pushConstantRangeCount=1; pl.pPushConstantRanges=&shape;
        VK_TRY(vkCreatePipelineLayout(device,&pl,nullptr,&pipe_layout));
        make_pipeline(code,pipeline);
        VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool.queueFamilyIndex=family; pool.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK_TRY(vkCreateCommandPool(device,&pool,nullptr,&commands));
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool=commands; ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount=1;
        VK_TRY(vkAllocateCommandBuffers(device,&ca,&cmd));
        VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_TRY(vkCreateFence(device,&fc,nullptr,&fence));
    }
    void make_pipeline(const std::vector<uint32_t> &code,VkPipeline &result_pipeline) {
        VkShaderModule shader{};
        VkShaderModuleCreateInfo sc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sc.codeSize=code.size()*4; sc.pCode=code.data();
        VK_TRY(vkCreateShaderModule(device,&sc,nullptr,&shader));
        VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cp.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT; cp.stage.module=shader; cp.stage.pName="main"; cp.layout=pipe_layout;
        auto result = vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&cp,nullptr,&result_pipeline);
        vkDestroyShaderModule(device,shader,nullptr);
        VK_TRY(result);
    }
    enum class Chain { projection, resident, bounce };
    void record(uint32_t k,uint32_t n,uint32_t m,uint32_t rows=1,uint32_t tokens=4,
                Chain chain=Chain::projection,const std::vector<uint32_t> &gate={},uint32_t weight_offset=0) {
        if (chain!=Chain::projection) make_pipeline(gate,gate_pipeline);
        if (chain==Chain::bounce) {
            VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ca.commandPool=commands; ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount=1;
            VK_TRY(vkAllocateCommandBuffers(device,&ca,&gate_cmd));
        }
        VK_TRY(vkResetCommandBuffer(cmd,0));
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_TRY(vkBeginCommandBuffer(cmd,&begin));
        // Queue submission makes preceding coherent host writes visible to this dispatch.
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe_layout,0,1,&set,indexed_weights ? 1 : 0,
                                    indexed_weights ? &weight_offset : nullptr);
        const uint32_t shape[]={k,n,m};
        vkCmdPushConstants(cmd,pipe_layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(shape),shape);
        if (timestamps) {
            vkCmdResetQueryPool(cmd,timestamps,0,2);
            vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,timestamps,0);
        }
        vkCmdDispatch(cmd,(n+rows-1)/rows,(m+tokens-1)/tokens,1);
        auto dispatch_gate = [&](VkCommandBuffer target) {
            vkCmdBindPipeline(target,VK_PIPELINE_BIND_POINT_COMPUTE,gate_pipeline);
            vkCmdBindDescriptorSets(target,VK_PIPELINE_BIND_POINT_COMPUTE,pipe_layout,0,1,&set,indexed_weights ? 1 : 0,
                                    indexed_weights ? &weight_offset : nullptr);
            vkCmdPushConstants(target,pipe_layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(shape),shape);
            vkCmdDispatch(target,(4096*m+63)/64,1,1);
        };
        if (chain==Chain::resident) {
            VkMemoryBarrier dependency{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            dependency.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
            dependency.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0,1,&dependency,0,nullptr,0,nullptr);
            dispatch_gate(cmd);
        }
        if (timestamps)
            vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,timestamps,1);
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT; barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        VK_TRY(vkEndCommandBuffer(cmd));
        if (gate_cmd) {
            VK_TRY(vkBeginCommandBuffer(gate_cmd,&begin));
            dispatch_gate(gate_cmd);
            vkCmdPipelineBarrier(gate_cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                                 0,1,&barrier,0,nullptr,0,nullptr);
            VK_TRY(vkEndCommandBuffer(gate_cmd));
        }
    }
    // Called only after fence completion and outside the host wall timer.
    double dispatch_ms() const {
        std::array<uint64_t,2> ticks{};
        VK_TRY(vkGetQueryPoolResults(device,timestamps,0,2,sizeof(ticks),ticks.data(),
                                     sizeof(uint64_t),VK_QUERY_RESULT_64_BIT));
        const uint64_t mask = UINT64_MAX >> (64 - timestamp_bits);
        return double((ticks[1] - ticks[0]) & mask) * timestamp_period_ns / 1e6;
    }

    void compute(const void *x,size_t in_bytes,void *y,size_t out_bytes, HostTimes *times = nullptr) {
        using Clock = std::chrono::steady_clock;
        auto mark = [&] { return times ? Clock::now() : Clock::time_point{}; };
        auto start = mark();
        std::memcpy(buffers[1].mapped,x,in_bytes);
        auto copied = mark();
        VK_TRY(vkResetFences(device,1,&fence));
        VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s.commandBufferCount=1; s.pCommandBuffers=&cmd;
        VK_TRY(vkQueueSubmit(queue,1,&s,fence));
        auto submitted = mark();
        VK_TRY(vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX));
        if (gate_cmd) {
            std::memcpy(y,buffers[2].mapped,out_bytes);
            std::memcpy(buffers[2].mapped,y,out_bytes);
            VK_TRY(vkResetFences(device,1,&fence));
            s.pCommandBuffers=&gate_cmd;
            VK_TRY(vkQueueSubmit(queue,1,&s,fence));
            VK_TRY(vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX));
        }
        auto ready = mark();
        std::memcpy(y,buffers[2].mapped,out_bytes);
        if (times) {
            using Milliseconds = std::chrono::duration<double,std::milli>;
            *times = {Milliseconds(copied-start).count(), Milliseconds(submitted-copied).count(),
                      Milliseconds(ready-submitted).count(), Milliseconds(Clock::now()-ready).count()};
        }
    }
    ~Adreno() {
        if (device) {
            vkDeviceWaitIdle(device);
            vkDestroyQueryPool(device,timestamps,nullptr);
            vkDestroyFence(device,fence,nullptr); vkDestroyCommandPool(device,commands,nullptr);
            vkDestroyPipeline(device,pipeline,nullptr); vkDestroyPipeline(device,gate_pipeline,nullptr);
            vkDestroyPipelineLayout(device,pipe_layout,nullptr); vkDestroyDescriptorPool(device,descriptors,nullptr);
            vkDestroyDescriptorSetLayout(device,layout,nullptr);
            for (auto &b:buffers) {
                if (b.mapped) vkUnmapMemory(device,b.memory);
                vkDestroyBuffer(device,b.handle,nullptr); vkFreeMemory(device,b.memory,nullptr);
            }
            vkDestroyDevice(device,nullptr);
        }
        if (instance) vkDestroyInstance(instance,nullptr);
    }
};
