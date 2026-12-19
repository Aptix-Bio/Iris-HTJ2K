/**
 * @file vulkan_test_device.hpp
 * @brief A Vulkan compute device for the tests alone, so the GPU stages' shaders run against the oracles in this
 * repository: on Mesa's software driver, lavapipe, on the Linux CI cells, and on a machine's own GPU where it has one,
 * a Mac's through a portability driver (MoltenVK) included.
 *
 * RTM Device_07
 *
 * The library holds no device: the consumer supplies one (DeviceQuestion_8). This one is the tests' own, the plainest
 * compute device the stages' concepts admit, written for these tests from the Vulkan specification: one instance, the
 * first device with a compute queue (a discrete GPU first), one queue, one command buffer, every buffer in host-visible
 * coherent memory and mapped for its life, a descriptor set a dispatch, a full memory barrier after each dispatch, and a
 * submission that is waited on. It is maintained only as far as the tests need, and is no model for a consumer's device:
 * it has no staging, no queues of work, no reuse of descriptor sets and no overlap of host and GPU.
 *
 * Its contract beyond RecordingDevice and ComputeDevice (priv/IrisHtj2kDevice.hpp):
 * - write_buffer copies at once into the buffer's mapped memory, so a test writes a buffer before it records a dispatch
 *   that reads it and runs that dispatch before it writes the buffer again;
 * - a new buffer is filled with FILL_BYTE, so a stage that reads a sample it never wrote reads that pattern and its test
 *   fails, where zeroed memory could pass;
 * - run() submits what was recorded and waits for it; read() returns a buffer's bytes once run() has returned;
 * - the Khronos validation layer is enabled where it is installed, and every error it reports is counted
 *   (validation_errors), which each test checks is zero;
 * - portability drivers are enumerated where the loader offers VK_KHR_portability_enumeration, and a device that offers
 *   VK_KHR_portability_subset is created with it enabled, as the specification requires.
 *
 * Include it in one source, after defining VOLK_IMPLEMENTATION there: volk loads Vulkan's loader at run time, so the
 * test links no Vulkan library and a cell without a driver fails open() by name.
 *
 * Copyright (c) 2026 Aptix Bio. Licensed under the MIT license.
 */
#ifndef IrisHtj2kVulkanTestDevice_hpp
#define IrisHtj2kVulkanTestDevice_hpp

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <volk.h>

#include "IrisHtj2kDevice.hpp"

namespace TestVulkan {

using Iris::Result;
using Iris::Htj2k::BufferDesc;
using Iris::Htj2k::PipelineDesc;

/// The byte every new buffer is filled with.
constexpr std::byte FILL_BYTE {0xCD};
/// Descriptor sets a pool holds before the next pool is made, and storage-buffer descriptors with them.
constexpr std::uint32_t SETS_A_POOL = 256;

namespace Detail {

/// A Vulkan structure value-initialized, its type set: every other member zero or null.
template <class Info>
    requires requires(Info info) { info.sType = VkStructureType {}; }
[[nodiscard]] Info make (VkStructureType type) noexcept
{
    Info info {};
    info.sType = type;
    return info;
}

/// A Vulkan call that failed, under `error`. RTM Device_07 (GpuAllocationCode_3.13): a buffer or its memory the device
/// could not allocate is GPU_ALLOCATION_FAILED, Iris-Headers' code for a GPU's allocation, apart from a kernel's working
/// memory (SIMD_ALLOCATION_FAILED).
inline Result failure (const std::string& what, VkResult code, Iris::HeadersError error = Iris::HeadersError::SIMD_INVALID_ARGUMENT)
{
    return Result::failure(Iris::Domain::IRIS_HEADERS, error,
                           "the Vulkan test device: " + what + " returned VkResult " + std::to_string(static_cast<int>(code)));
}
inline Result refusal (const std::string& what)
{
    return Result::failure(Iris::Domain::IRIS_HEADERS, Iris::HeadersError::SIMD_INVALID_ARGUMENT, "the Vulkan test device: " + what);
}

/// The instance, the device and what every recording shares; destroyed once the last buffer and pipeline that hold it
/// are gone, after the device is idle. Held as Context, made only by create_context.
struct Context_t {
    VkInstance                    instance  = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT      messenger = VK_NULL_HANDLE;
    VkPhysicalDevice              physical  = VK_NULL_HANDLE;
    VkDevice                      device    = VK_NULL_HANDLE;
    VkQueue                       queue     = VK_NULL_HANDLE;
    VkCommandPool                 commands  = VK_NULL_HANDLE;
    VkCommandBuffer               command   = VK_NULL_HANDLE;
    VkFence                       fence     = VK_NULL_HANDLE;
    std::vector<VkDescriptorPool> pools;
    std::uint32_t                 family      = 0;
    std::uint32_t                 memory_type = 0;
    bool                          recording   = false;
    std::uint32_t                 validation_errors = 0;
    std::string                   last_validation_error;
    std::string                   name;

    Context_t () = default;
    Context_t (const Context_t&) = delete;
    Context_t& operator= (const Context_t&) = delete;
    ~Context_t ()
    {
        if (device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device);
            for (VkDescriptorPool pool : pools) vkDestroyDescriptorPool(device, pool, nullptr);
            if (fence != VK_NULL_HANDLE) vkDestroyFence(device, fence, nullptr);
            if (commands != VK_NULL_HANDLE) vkDestroyCommandPool(device, commands, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (messenger != VK_NULL_HANDLE) vkDestroyDebugUtilsMessengerEXT(instance, messenger, nullptr);
        if (instance != VK_NULL_HANDLE) vkDestroyInstance(instance, nullptr);
    }
};

using Context = std::shared_ptr<Context_t>;
/// What a context is made for: the application name the driver is given.
struct ContextDesc {
    const char* application = "IrisHtj2kGpuTests";
};

inline VKAPI_ATTR VkBool32 VKAPI_CALL on_validation_message (VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
                                                             const VkDebugUtilsMessengerCallbackDataEXT* data, void* user)
{
    if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0) {
        auto& context = *static_cast<Context_t*>(user);
        ++context.validation_errors;
        context.last_validation_error = data->pMessage;
    }
    return VK_FALSE;
}

inline bool has_layer (const char* name)
{
    std::uint32_t count = 0;
    vkEnumerateInstanceLayerProperties(&count, nullptr);
    std::vector<VkLayerProperties> layers(count);
    vkEnumerateInstanceLayerProperties(&count, layers.data());
    return std::any_of(layers.begin(), layers.end(), [name](const VkLayerProperties& layer) { return std::strcmp(layer.layerName, name) == 0; });
}

/// Whether `name` is offered, into `offered`: among the loader's instance extensions where `physical` is
/// VK_NULL_HANDLE, else among `physical`'s device extensions. A failed enumeration returns its VkResult, so an
/// extension the loader could not list is refused by name instead of read as absent.
inline Result has_extension (const char* name, VkPhysicalDevice physical, bool& offered)
{
    std::uint32_t count = 0;
    const auto enumerate = [physical, &count](VkExtensionProperties* properties) {
        return physical == VK_NULL_HANDLE ? vkEnumerateInstanceExtensionProperties(nullptr, &count, properties)
                                          : vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, properties);
    };
    VkResult listed = enumerate(nullptr);
    if (listed != VK_SUCCESS) return failure(std::string("listing the extensions, for ") + name, listed);
    std::vector<VkExtensionProperties> extensions(count);
    listed = enumerate(extensions.data());
    if (listed != VK_SUCCESS) return failure(std::string("listing the extensions, for ") + name, listed);
    offered = std::any_of(extensions.begin(), extensions.end(), [name](const VkExtensionProperties& extension) { return std::strcmp(extension.extensionName, name) == 0; });
    return Result::success();
}

/// The first physical device with a compute queue, a discrete GPU before any other; its queue family into `family`.
inline VkPhysicalDevice choose_device (VkInstance instance, std::uint32_t& family)
{
    std::uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance, &count, devices.data());
    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    for (VkPhysicalDevice device : devices) {
        std::uint32_t families = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(device, &families, nullptr);
        std::vector<VkQueueFamilyProperties> properties(families);
        vkGetPhysicalDeviceQueueFamilyProperties(device, &families, properties.data());
        const auto compute = std::find_if(properties.begin(), properties.end(),
                                          [](const VkQueueFamilyProperties& p) { return (p.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0; });
        if (compute == properties.end()) continue;
        VkPhysicalDeviceProperties described {};
        vkGetPhysicalDeviceProperties(device, &described);
        const bool discrete = described.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        if (chosen != VK_NULL_HANDLE && !discrete) continue;
        chosen = device;
        family = static_cast<std::uint32_t>(compute - properties.begin());
        if (discrete) break;
    }
    return chosen;
}

/// A pipeline's objects, destroyed with it.
struct PipelineObjects {
    Context context;
    VkShaderModule           shader   = VK_NULL_HANDLE;
    VkDescriptorSetLayout    layout   = VK_NULL_HANDLE;
    VkPipelineLayout         pipeline_layout = VK_NULL_HANDLE;
    VkPipeline               pipeline = VK_NULL_HANDLE;
    std::uint32_t            buffers  = 0;
    std::uint32_t            push_constant_bytes = 0;

    PipelineObjects () = default;
    PipelineObjects (const PipelineObjects&) = delete;
    PipelineObjects& operator= (const PipelineObjects&) = delete;
    ~PipelineObjects ()
    {
        const VkDevice device = context->device;
        if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, pipeline, nullptr);
        if (pipeline_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
        if (layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, layout, nullptr);
        if (shader != VK_NULL_HANDLE) vkDestroyShaderModule(device, shader, nullptr);
    }
};

/// A buffer's objects, destroyed with it.
struct BufferObjects {
    Context context;
    VkBuffer                 buffer = VK_NULL_HANDLE;
    VkDeviceMemory           memory = VK_NULL_HANDLE;
    std::byte*               mapped = nullptr;
    std::uint32_t            size   = 0;

    BufferObjects () = default;
    BufferObjects (const BufferObjects&) = delete;
    BufferObjects& operator= (const BufferObjects&) = delete;
    ~BufferObjects ()
    {
        const VkDevice device = context->device;
        if (buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, buffer, nullptr);
        if (memory != VK_NULL_HANDLE) vkFreeMemory(device, memory, nullptr);   // unmaps it
    }
};

/// A context made into `out`: Vulkan's loader, an instance of Vulkan 1.1, the device chosen and its compute queue.
inline Result create_context (const ContextDesc& desc, Context& out)
{
    VkResult made = volkInitialize();
    if (made != VK_SUCCESS) return failure("volkInitialize (no Vulkan loader found)", made);
    auto context = std::make_shared<Context_t>();
    const char* validation = "VK_LAYER_KHRONOS_validation";
    bool debug_utils = false;
    bool portability_enumeration = false;
    Result offered = has_extension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME, VK_NULL_HANDLE, debug_utils);
    if (offered.failed()) return offered;
    offered = has_extension(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME, VK_NULL_HANDLE, portability_enumeration);
    if (offered.failed()) return offered;
    const bool validated = has_layer(validation) && debug_utils;
    auto application = make<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
    application.pApplicationName = desc.application;
    application.apiVersion = VK_API_VERSION_1_1;
    auto instance = make<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    instance.pApplicationInfo = &application;
    std::vector<const char*> extensions;
    if (validated) {
        instance.enabledLayerCount = 1;
        instance.ppEnabledLayerNames = &validation;
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    // A portability driver (MoltenVK, KosmicKrisp) is listed only to an instance that enumerates portability drivers.
    if (portability_enumeration) {
        extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        instance.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
    instance.enabledExtensionCount = static_cast<std::uint32_t>(extensions.size());
    instance.ppEnabledExtensionNames = extensions.data();
    made = vkCreateInstance(&instance, nullptr, &context->instance);
    if (made != VK_SUCCESS) return failure("vkCreateInstance", made);
    volkLoadInstance(context->instance);
    if (validated) {
        auto messenger = make<VkDebugUtilsMessengerCreateInfoEXT>(VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT);
        messenger.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
        messenger.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT;
        messenger.pfnUserCallback = on_validation_message;
        messenger.pUserData = context.get();
        made = vkCreateDebugUtilsMessengerEXT(context->instance, &messenger, nullptr, &context->messenger);
        if (made != VK_SUCCESS) return failure("vkCreateDebugUtilsMessengerEXT", made);
    }
    context->physical = choose_device(context->instance, context->family);
    if (context->physical == VK_NULL_HANDLE) return refusal("no physical device with a compute queue");
    VkPhysicalDeviceProperties properties {};
    vkGetPhysicalDeviceProperties(context->physical, &properties);
    context->name = properties.deviceName;
    if (validated) context->name += " (validated)";

    const float priority = 1.0f;
    auto queue = make<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    queue.queueFamilyIndex = context->family;
    queue.queueCount = 1;
    queue.pQueuePriorities = &priority;
    auto created = make<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    created.queueCreateInfoCount = 1;
    created.pQueueCreateInfos = &queue;
    // A device that offers VK_KHR_portability_subset must be created with it enabled
    // (VUID-VkDeviceCreateInfo-pProperties-04451). Its name is spelled out: the macro is in vulkan_beta.h, which this
    // file does not include.
    std::vector<const char*> device_extensions;
    const char* portability_subset = "VK_KHR_portability_subset";
    bool subset = false;
    offered = has_extension(portability_subset, context->physical, subset);
    if (offered.failed()) return offered;
    if (subset) device_extensions.push_back(portability_subset);
    created.enabledExtensionCount = static_cast<std::uint32_t>(device_extensions.size());
    created.ppEnabledExtensionNames = device_extensions.data();
    made = vkCreateDevice(context->physical, &created, nullptr, &context->device);
    if (made != VK_SUCCESS) return failure("vkCreateDevice", made);
    volkLoadDevice(context->device);
    vkGetDeviceQueue(context->device, context->family, 0, &context->queue);

    VkPhysicalDeviceMemoryProperties memory {};
    vkGetPhysicalDeviceMemoryProperties(context->physical, &memory);
    constexpr VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    context->memory_type = memory.memoryTypeCount;
    for (std::uint32_t type = 0; type < memory.memoryTypeCount; ++type) {
        if ((memory.memoryTypes[type].propertyFlags & host) == host) {
            context->memory_type = type;
            break;
        }
    }
    if (context->memory_type == memory.memoryTypeCount) return refusal("no host-visible coherent memory on " + context->name);

    auto pool = make<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
    pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool.queueFamilyIndex = context->family;
    made = vkCreateCommandPool(context->device, &pool, nullptr, &context->commands);
    if (made != VK_SUCCESS) return failure("vkCreateCommandPool", made);
    auto command = make<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    command.commandPool = context->commands;
    command.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command.commandBufferCount = 1;
    made = vkAllocateCommandBuffers(context->device, &command, &context->command);
    if (made != VK_SUCCESS) return failure("vkAllocateCommandBuffers", made);
    auto fence = make<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
    made = vkCreateFence(context->device, &fence, nullptr, &context->fence);
    if (made != VK_SUCCESS) return failure("vkCreateFence", made);
    out = std::move(context);
    return Result::success();
}

} // namespace Detail

/// The tests' Vulkan device (this file's banner). Made by open().
class Device {
public:
    /// A compute pipeline: its objects, released when the pipeline is.
    struct Pipeline {
        std::unique_ptr<Detail::PipelineObjects> objects;
    };
    /// A buffer in host-visible coherent memory, mapped for its life.
    struct Buffer {
        std::unique_ptr<Detail::BufferObjects> objects;
        [[nodiscard]] std::uint32_t bytes () const noexcept { return objects->size; }
    };

    /// The device opened into `device`: Vulkan's loader, an instance of Vulkan 1.1 (the SPIR-V 1.3 the stages are compiled
    /// to), the device chosen and its compute queue.
    /// @return Success; a failure naming what was missing: the loader, a device with a compute queue, or the call refused.
    [[nodiscard]] static Result open (std::optional<Device>& device) noexcept
    {
        try {
            Detail::Context context;
            const Result made = Detail::create_context(Detail::ContextDesc {}, context);
            if (made.failed()) return made;
            device.emplace(Device(std::move(context)));
            return Result::success();
        } catch (const std::exception& error) {
            return Detail::refusal(std::string("opening threw ") + error.what());
        }
    }

    /// The device's name, as its driver gives it.
    [[nodiscard]] const std::string& name () const noexcept { return _context->name; }
    /// The errors the validation layer reported since the device opened; 0 where the layer is not installed.
    [[nodiscard]] std::uint32_t validation_errors () const noexcept { return _context->validation_errors; }
    /// The last of them.
    [[nodiscard]] const std::string& last_validation_error () const noexcept { return _context->last_validation_error; }

    [[nodiscard]] Result create_pipeline (const PipelineDesc& desc, std::optional<Pipeline>& made) noexcept
    {
        try {
            return make_pipeline(desc, made);
        } catch (const std::exception& error) {
            return Detail::refusal(std::string("create_pipeline threw ") + error.what());
        }
    }

    [[nodiscard]] Result create_buffer (const BufferDesc& desc, std::optional<Buffer>& made) noexcept
    {
        try {
            return make_buffer(desc, made);
        } catch (const std::exception& error) {
            return Detail::refusal(std::string("create_buffer threw ") + error.what());
        }
    }

    [[nodiscard]] Result write_buffer (const Buffer& buffer, std::size_t offset, std::span<const std::byte> bytes) noexcept
    {
        if (offset % Iris::Htj2k::WORD_BYTES != 0 || bytes.size() % Iris::Htj2k::WORD_BYTES != 0 || offset > buffer.bytes() ||
            bytes.size() > buffer.bytes() - offset) {
            return Detail::refusal("write_buffer of " + std::to_string(bytes.size()) + " bytes at " + std::to_string(offset) + " into a buffer of " +
                                   std::to_string(buffer.bytes()));
        }
        std::memcpy(buffer.objects->mapped + offset, bytes.data(), bytes.size());
        return Result::success();
    }

    [[nodiscard]] Result dispatch (const Iris::Htj2k::Dispatch<Device>& dispatch) noexcept
    {
        try {
            return record(dispatch);
        } catch (const std::exception& error) {
            return Detail::refusal(std::string("dispatch threw ") + error.what());
        }
    }

    /// What was recorded submitted and waited for; the descriptor sets released and the command buffer begun anew.
    [[nodiscard]] Result run () noexcept
    {
        Detail::Context_t& context = *_context;
        if (!context.recording) return Result::success();
        context.recording = false;
        VkResult made = vkEndCommandBuffer(context.command);
        if (made != VK_SUCCESS) return Detail::failure("vkEndCommandBuffer", made);
        auto submit = Detail::make<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &context.command;
        made = vkQueueSubmit(context.queue, 1, &submit, context.fence);
        if (made != VK_SUCCESS) return Detail::failure("vkQueueSubmit", made);
        made = vkWaitForFences(context.device, 1, &context.fence, VK_TRUE, UINT64_MAX);
        if (made != VK_SUCCESS) return Detail::failure("vkWaitForFences", made);
        vkResetFences(context.device, 1, &context.fence);
        vkResetCommandBuffer(context.command, 0);
        for (VkDescriptorPool pool : context.pools) vkResetDescriptorPool(context.device, pool, 0);
        return Result::success();
    }

    /// A buffer's bytes, read after run() has returned.
    [[nodiscard]] std::span<const std::byte> read (const Buffer& buffer) const noexcept
    {
        return {buffer.objects->mapped, buffer.objects->size};
    }

private:
    explicit Device (Detail::Context context) : _context(std::move(context)) {}

    Result make_pipeline (const PipelineDesc& desc, std::optional<Pipeline>& made)
    {
        using namespace Iris::Htj2k;
        if (desc.spirv.empty() || desc.buffers > BUFFERS_MAX || desc.push_constant_bytes > PUSH_CONSTANT_BYTES_MAX ||
            desc.push_constant_bytes % WORD_BYTES != 0) {
            return Detail::refusal("a pipeline of " + std::to_string(desc.spirv.size()) + " SPIR-V words, " + std::to_string(desc.buffers) +
                                   " buffers and " + std::to_string(desc.push_constant_bytes) + " bytes of push constants");
        }
        auto objects = std::make_unique<Detail::PipelineObjects>();
        objects->context = _context;
        objects->buffers = desc.buffers;
        objects->push_constant_bytes = desc.push_constant_bytes;
        const VkDevice device = _context->device;
        auto shader = Detail::make<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
        shader.codeSize = desc.spirv.size_bytes();
        shader.pCode = desc.spirv.data();
        VkResult result = vkCreateShaderModule(device, &shader, nullptr, &objects->shader);
        if (result != VK_SUCCESS) return Detail::failure("vkCreateShaderModule", result);
        std::vector<VkDescriptorSetLayoutBinding> bindings(desc.buffers);
        for (std::uint32_t at = 0; at < desc.buffers; ++at) {
            bindings[at] = {FIRST_BUFFER_BINDING + at, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        auto layout = Detail::make<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        layout.bindingCount = desc.buffers;
        layout.pBindings = bindings.data();
        result = vkCreateDescriptorSetLayout(device, &layout, nullptr, &objects->layout);
        if (result != VK_SUCCESS) return Detail::failure("vkCreateDescriptorSetLayout", result);
        const VkPushConstantRange range {VK_SHADER_STAGE_COMPUTE_BIT, 0, desc.push_constant_bytes};
        auto pipeline_layout = Detail::make<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
        pipeline_layout.setLayoutCount = 1;
        pipeline_layout.pSetLayouts = &objects->layout;
        pipeline_layout.pushConstantRangeCount = desc.push_constant_bytes > 0 ? 1 : 0;
        pipeline_layout.pPushConstantRanges = &range;
        result = vkCreatePipelineLayout(device, &pipeline_layout, nullptr, &objects->pipeline_layout);
        if (result != VK_SUCCESS) return Detail::failure("vkCreatePipelineLayout", result);
        const std::string entry(desc.entry);
        auto pipeline = Detail::make<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
        pipeline.stage = Detail::make<VkPipelineShaderStageCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
        pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline.stage.module = objects->shader;
        pipeline.stage.pName = entry.c_str();
        pipeline.layout = objects->pipeline_layout;
        result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &objects->pipeline);
        if (result != VK_SUCCESS) return Detail::failure("vkCreateComputePipelines", result);
        made.emplace(Pipeline {std::move(objects)});
        return Result::success();
    }

    Result make_buffer (const BufferDesc& desc, std::optional<Buffer>& made)
    {
        if (desc.bytes == 0 || desc.bytes % Iris::Htj2k::WORD_BYTES != 0) return Detail::refusal("a buffer of " + std::to_string(desc.bytes) + " bytes");
        auto objects = std::make_unique<Detail::BufferObjects>();
        objects->context = _context;
        objects->size = desc.bytes;
        const VkDevice device = _context->device;
        auto buffer = Detail::make<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        buffer.size = desc.bytes;
        buffer.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        buffer.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkResult result = vkCreateBuffer(device, &buffer, nullptr, &objects->buffer);
        if (result != VK_SUCCESS) return Detail::failure("vkCreateBuffer of " + std::to_string(desc.bytes) + " bytes", result, Iris::HeadersError::GPU_ALLOCATION_FAILED);
        VkMemoryRequirements needs {};
        vkGetBufferMemoryRequirements(device, objects->buffer, &needs);
        if ((needs.memoryTypeBits & (1u << _context->memory_type)) == 0) return Detail::refusal("a buffer that host-visible memory cannot hold");
        auto allocate = Detail::make<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
        allocate.allocationSize = needs.size;
        allocate.memoryTypeIndex = _context->memory_type;
        result = vkAllocateMemory(device, &allocate, nullptr, &objects->memory);
        if (result != VK_SUCCESS) return Detail::failure("vkAllocateMemory of " + std::to_string(needs.size) + " bytes", result, Iris::HeadersError::GPU_ALLOCATION_FAILED);
        result = vkBindBufferMemory(device, objects->buffer, objects->memory, 0);
        if (result != VK_SUCCESS) return Detail::failure("vkBindBufferMemory", result);
        void* mapped = nullptr;
        result = vkMapMemory(device, objects->memory, 0, VK_WHOLE_SIZE, 0, &mapped);
        if (result != VK_SUCCESS) return Detail::failure("vkMapMemory", result);
        objects->mapped = static_cast<std::byte*>(mapped);
        std::fill_n(objects->mapped, desc.bytes, FILL_BYTE);
        made.emplace(Buffer {std::move(objects)});
        return Result::success();
    }

    /// A descriptor set for `layout` from the last pool, a new pool made when it is full.
    Result descriptor_set (VkDescriptorSetLayout layout, VkDescriptorSet& set)
    {
        Detail::Context_t& context = *_context;
        auto allocate = Detail::make<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &layout;
        if (!context.pools.empty()) {
            allocate.descriptorPool = context.pools.back();
            const VkResult from_last = vkAllocateDescriptorSets(context.device, &allocate, &set);
            if (from_last == VK_SUCCESS) return Result::success();   // else the last pool is full: a new one below
        }
        const VkDescriptorPoolSize size {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, SETS_A_POOL * Iris::Htj2k::BUFFERS_MAX};
        auto pool = Detail::make<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        pool.maxSets = SETS_A_POOL;
        pool.poolSizeCount = 1;
        pool.pPoolSizes = &size;
        VkDescriptorPool made = VK_NULL_HANDLE;
        VkResult result = vkCreateDescriptorPool(context.device, &pool, nullptr, &made);
        if (result != VK_SUCCESS) return Detail::failure("vkCreateDescriptorPool", result);
        context.pools.push_back(made);
        allocate.descriptorPool = made;
        result = vkAllocateDescriptorSets(context.device, &allocate, &set);
        return result == VK_SUCCESS ? Result::success() : Detail::failure("vkAllocateDescriptorSets", result);
    }

    Result record (const Iris::Htj2k::Dispatch<Device>& dispatch)
    {
        using namespace Iris::Htj2k;
        const Detail::PipelineObjects& pipeline = *dispatch.pipeline.objects;
        const bool groups_fit = std::all_of(dispatch.groups.begin(), dispatch.groups.end(),
                                            [](std::uint32_t groups) { return groups >= 1 && groups <= WORKGROUPS_MAX; });
        if (dispatch.buffers.size() != pipeline.buffers || dispatch.push_constants.size() != pipeline.push_constant_bytes || !groups_fit) {
            return Detail::refusal("a dispatch of " + std::to_string(dispatch.buffers.size()) + " buffers and " +
                                   std::to_string(dispatch.push_constants.size()) + " bytes of push constants, groups " +
                                   std::to_string(dispatch.groups[0]) + " x " + std::to_string(dispatch.groups[1]) + " x " +
                                   std::to_string(dispatch.groups[2]) + ", to a pipeline of " + std::to_string(pipeline.buffers) +
                                   " buffers and " + std::to_string(pipeline.push_constant_bytes) + " bytes");
        }
        Detail::Context_t& context = *_context;
        if (!context.recording) {
            auto begin = Detail::make<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
            begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            const VkResult begun = vkBeginCommandBuffer(context.command, &begin);
            if (begun != VK_SUCCESS) return Detail::failure("vkBeginCommandBuffer", begun);
            context.recording = true;
        }
        VkDescriptorSet set = VK_NULL_HANDLE;
        const Result allocated = descriptor_set(pipeline.layout, set);
        if (allocated.failed()) return allocated;
        std::vector<VkDescriptorBufferInfo> infos(dispatch.buffers.size());
        std::vector<VkWriteDescriptorSet> writes(dispatch.buffers.size());
        for (std::size_t at = 0; at < dispatch.buffers.size(); ++at) {
            infos[at] = {dispatch.buffers[at]->objects->buffer, 0, VK_WHOLE_SIZE};
            writes[at] = Detail::make<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
            writes[at].dstSet = set;
            writes[at].dstBinding = FIRST_BUFFER_BINDING + static_cast<std::uint32_t>(at);
            writes[at].descriptorCount = 1;
            writes[at].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[at].pBufferInfo = &infos[at];
        }
        vkUpdateDescriptorSets(context.device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
        vkCmdBindPipeline(context.command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline);
        vkCmdBindDescriptorSets(context.command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline_layout, 0, 1, &set, 0, nullptr);
        if (!dispatch.push_constants.empty()) {
            vkCmdPushConstants(context.command, pipeline.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               static_cast<std::uint32_t>(dispatch.push_constants.size()), dispatch.push_constants.data());
        }
        vkCmdDispatch(context.command, dispatch.groups[0], dispatch.groups[1], dispatch.groups[2]);
        // Each dispatch sees what the one before it wrote, and the host what the last one wrote once run() returns.
        auto barrier = Detail::make<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(context.command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        return Result::success();
    }

    Detail::Context _context;
};

static_assert(Iris::Htj2k::ComputeDevice<Device>, "the test device offers every operation the stages and the batch functions use");

} // namespace TestVulkan
#endif // IrisHtj2kVulkanTestDevice_hpp
