/**
 * @file IrisHtj2kVulkan.cpp
 * @brief The rudimentary Vulkan device (IrisHtj2kDevice.hpp): the one source that includes Vulkan.
 *
 * RTM Device_01
 *
 * Built as a Vulkan tutorial builds its first compute program: Vulkan 1.3 loaded at run time
 * through volk, so the library links no Vulkan library; one compute queue; a timeline semaphore
 * that each submission signals with its ticket, so whether a submission has completed is one read
 * with no wait; one memory allocation a buffer; and a global memory barrier after each copy and
 * dispatch, so each command sees what the commands before it wrote. A submission's command buffer
 * and descriptor pools are reused once its ticket has completed, and a new set is made when none
 * has; a write's staging buffer is made for it and destroyed once its submission completes. Nothing
 * waits but flush and the destructor, both cold paths.
 *
 * Every Vulkan object is held by an Owned, which destroys it, so a step that throws frees what was
 * made, and the State frees its objects in reverse order of declaration. A dropped buffer or
 * pipeline is marked retired with the last ticket that used it, and destroyed once that ticket has
 * completed. Inside this file a failure throws a Failure; each public call returns it as a Result
 * (CONTRIBUTING.md rule 6).
 *
 * Copyright (c) 2026 Aptix Bio. Licensed under the MIT license.
 */
#include "IrisHtj2kDevice.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <new>
#include <string>
#include <utility>
#include <vector>

// volk's entry points are global function pointers; in a namespace of this library's own they
// cannot meet a consumer's volk or the Vulkan loader's exported symbols at link time. volk's
// VOLK_NAMESPACE names its namespace `volk`, which a consumer built with the same option would
// share, so the name is replaced for this one source.
#define VOLK_IMPLEMENTATION
#define VOLK_NAMESPACE
#define volk iris_htj2k_volk
#include <volk.h>
#undef volk
// Fails to compile where the volk in use ignores VOLK_NAMESPACE (an older installed one), whose
// entry points would be global again.
static_assert(sizeof(&iris_htj2k_volk::vkCreateInstance) > 0, "volk's entry points are in this library's namespace");

namespace Iris {
namespace Htj2k {

namespace {

constexpr std::uint32_t VULKAN_VERSION          = VK_API_VERSION_1_3;
constexpr const char*   VALIDATION_LAYER        = "VK_LAYER_KHRONOS_validation";
/// A portability driver (MoltenVK and KosmicKrisp on macOS) is listed only to an instance that
/// enables this extension and its flag; without them vkCreateInstance returns
/// VK_ERROR_INCOMPATIBLE_DRIVER on a Mac with a GPU (Vulkan specification, VK_KHR_portability_enumeration).
constexpr const char*   PORTABILITY_ENUMERATION = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
/// A device that lists this extension must have it enabled (VK_KHR_portability_subset).
constexpr const char*   PORTABILITY_SUBSET      = "VK_KHR_portability_subset";
constexpr float         QUEUE_PRIORITY          = 1.0F;
/// The descriptor sets one pool of a submission holds before the next pool is used.
constexpr std::uint32_t SETS_A_POOL             = 64;
/// The ticket before any submission: a resource never recorded, a submission never used.
constexpr Ticket        NO_TICKET               = 0;
/// Room for the reason a device is lost, reserved so a noexcept read can record it without allocating.
constexpr std::size_t   LOST_REASON_RESERVE     = 64;
/// The physical device types, most preferred first: a discrete GPU, then an integrated one, then
/// any other (a CPU's software driver among them).
constexpr std::array PREFERENCE{VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
                                VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU, VK_PHYSICAL_DEVICE_TYPE_CPU, VK_PHYSICAL_DEVICE_TYPE_OTHER};

/// A failure inside this file, returned as a Result by the public call it unwinds to.
struct Failure : std::exception {
    HeadersError code;
    std::string  message;
    Failure (HeadersError failed, std::string text) : code(failed), message(std::move(text)) {}
    [[nodiscard]] const char* what () const noexcept override { return message.c_str(); }
};

[[noreturn]] void fail (std::string message)
{
    throw Failure(HeadersError::SIMD_INVALID_ARGUMENT, std::move(message));
}

/// Throws naming `call` and its result unless it succeeded; out of memory is SIMD_ALLOCATION_FAILED.
void check (const char* call, VkResult result)
{
    if (result == VK_SUCCESS) return;
    const bool memory = result == VK_ERROR_OUT_OF_HOST_MEMORY || result == VK_ERROR_OUT_OF_DEVICE_MEMORY;
    throw Failure(memory ? HeadersError::SIMD_ALLOCATION_FAILED : HeadersError::SIMD_INVALID_ARGUMENT,
                  std::string(call) + " returned VkResult " + std::to_string(static_cast<std::int32_t>(result)));
}

/// The public calls' one boundary: runs `body`, returning what it throws as a Result.
template <class Body>
Result guarded (const char* call, Body&& body) noexcept
{
    try {
        body();
        return Result::success();
    } catch (const Failure& failure) {
        return Result::failure(Domain::IRIS_HEADERS, failure.code, std::string(call) + ": " + failure.message);
    } catch (const std::bad_alloc&) {
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_ALLOCATION_FAILED, std::string(call) + ": out of host memory");
    } catch (...) {
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT, std::string(call) + ": an unknown exception");
    }
}

} // namespace

namespace {

void destroy (const VulkanDevice_t::State& state, VkInstance handle) noexcept;
void destroy (const VulkanDevice_t::State& state, VkDebugUtilsMessengerEXT handle) noexcept;
void destroy (const VulkanDevice_t::State& state, VkDevice handle) noexcept;
void destroy (const VulkanDevice_t::State& state, VkCommandPool handle) noexcept;
void destroy (const VulkanDevice_t::State& state, VkSemaphore handle) noexcept;
void destroy (const VulkanDevice_t::State& state, VkBuffer handle) noexcept;
void destroy (const VulkanDevice_t::State& state, VkDeviceMemory handle) noexcept;
void destroy (const VulkanDevice_t::State& state, VkDescriptorSetLayout handle) noexcept;
void destroy (const VulkanDevice_t::State& state, VkPipelineLayout handle) noexcept;
void destroy (const VulkanDevice_t::State& state, VkPipeline handle) noexcept;
void destroy (const VulkanDevice_t::State& state, VkShaderModule handle) noexcept;
void destroy (const VulkanDevice_t::State& state, VkDescriptorPool handle) noexcept;

/// The one owner of a Vulkan object: destroys it when it goes or is reset, so nothing is freed by
/// hand and a step that throws frees what it made.
template <class Handle>
class Owned {
public:
    Owned () noexcept = default;
    Owned (const Owned&) = delete;
    Owned& operator= (const Owned&) = delete;
    Owned (Owned&& other) noexcept : _state(std::exchange(other._state, nullptr)), _handle(std::exchange(other._handle, Handle{})) {}
    Owned& operator= (Owned&& other) noexcept
    {
        if (this == &other) return *this;
        reset();
        _state  = std::exchange(other._state, nullptr);
        _handle = std::exchange(other._handle, Handle{});
        return *this;
    }
    ~Owned () { reset(); }
    [[nodiscard]] Handle get () const noexcept { return _handle; }
    /// Where a vkCreate call writes the object `state` owns from now on.
    [[nodiscard]] Handle* out (const VulkanDevice_t::State& state) noexcept
    {
        reset();
        _state = &state;
        return &_handle;
    }
    void reset () noexcept
    {
        if (_state != nullptr && _handle != Handle{}) destroy(*_state, _handle);
        _state  = nullptr;
        _handle = Handle{};
    }
private:
    const VulkanDevice_t::State* _state = nullptr;
    Handle                       _handle{};
};

} // namespace

struct VulkanDevice_t::State {
    struct BufferSlot {
        Owned<VkDeviceMemory> memory;   // declared first, so freed after the buffer
        Owned<VkBuffer>       buffer;
        std::byte*            mapped  = nullptr;  // host-coherent memory, mapped for the buffer's life
        Ticket                used    = NO_TICKET;
        bool                  live    = false;
        bool                  retired = false;
    };
    struct PipelineSlot {
        Owned<VkDescriptorSetLayout> sets;
        Owned<VkPipelineLayout>      layout;
        Owned<VkPipeline>            pipeline;  // declared last, so destroyed first
        std::uint32_t                buffers             = 0;
        std::uint32_t                push_constant_bytes = 0;
        Ticket                       used    = NO_TICKET;
        bool                         live    = false;
        bool                         retired = false;
    };
    /// A submission's objects, reused once its ticket has completed. Its command buffer is freed
    /// with the command pool.
    struct Submission {
        VkCommandBuffer                       commands = VK_NULL_HANDLE;
        std::vector<Owned<VkDescriptorPool>>  pools;
        std::size_t                           pool         = 0;  // the pool sets are taken from now
        std::uint32_t                         sets_in_pool = 0;
        std::vector<std::uint32_t>            staging;           // buffer slots destroyed once it completes
        Ticket                                ticket = NO_TICKET;
    };

    State () = default;
    State (const State&) = delete;
    State& operator= (const State&) = delete;
    State (State&&) = delete;
    State& operator= (State&&) = delete;
    /// Waits for the device to finish (a cold path); then every Owned frees its object, in reverse
    /// order of declaration: the slots and pools, the semaphore and command pool, the device, the
    /// messenger and the instance.
    ~State ();

    Owned<VkInstance>                instance;
    Owned<VkDebugUtilsMessengerEXT>  messenger;
    std::uint64_t                    validation_errors = 0;
    VkPhysicalDevice                 physical  = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memory_types{};
    std::string                      name;
    /// The most storage buffers a shader stage binds on this device (maxPerStageDescriptorStorageBuffers).
    std::uint32_t                    storage_buffers_max = 0;
    VolkDeviceTable                  table{};
    Owned<VkDevice>                  device;
    std::uint32_t                    family    = 0;
    VkQueue                          queue     = VK_NULL_HANDLE;
    Owned<VkCommandPool>             command_pool;
    Owned<VkSemaphore>               timeline;
    std::vector<BufferSlot>          buffers;
    std::vector<PipelineSlot>        pipelines;
    std::vector<Submission>          submissions;
    /// The submission recording now, an index into `submissions`, if any.
    std::optional<std::size_t>       open;
    /// The ticket the next submission takes, and the last one handed to the GPU.
    Ticket                           next_ticket    = NO_TICKET + 1;
    Ticket                           last_submitted = NO_TICKET;
    /// Why the device is lost, once a read that returns no Result found it so; every later call
    /// that returns a Result fails with it.
    std::string                      lost;  // reserved at creation, so assigning a reason allocates nothing

    void check_alive () const { if (!lost.empty()) fail("the device was lost: " + lost); }
    [[nodiscard]] Ticket completed () const;
    void release_completed ();
    [[nodiscard]] std::uint32_t make_buffer (std::uint32_t bytes, Memory memory, VkBufferUsageFlags usage);
    [[nodiscard]] Submission& recording ();
    [[nodiscard]] VkDescriptorSet descriptor_set (Submission& submission, VkDescriptorSetLayout layout);
    void barrier (VkCommandBuffer commands, VkPipelineStageFlags2 after, VkAccessFlags2 written) const;
};

namespace {

using State = VulkanDevice_t::State;

void destroy (const State&, VkInstance handle) noexcept { vkDestroyInstance(handle, nullptr); }
void destroy (const State& state, VkDebugUtilsMessengerEXT handle) noexcept { vkDestroyDebugUtilsMessengerEXT(state.instance.get(), handle, nullptr); }
void destroy (const State& state, VkDevice handle) noexcept { state.table.vkDestroyDevice(handle, nullptr); }
void destroy (const State& state, VkCommandPool handle) noexcept { state.table.vkDestroyCommandPool(state.device.get(), handle, nullptr); }
void destroy (const State& state, VkSemaphore handle) noexcept { state.table.vkDestroySemaphore(state.device.get(), handle, nullptr); }
void destroy (const State& state, VkBuffer handle) noexcept { state.table.vkDestroyBuffer(state.device.get(), handle, nullptr); }
void destroy (const State& state, VkDeviceMemory handle) noexcept { state.table.vkFreeMemory(state.device.get(), handle, nullptr); }
void destroy (const State& state, VkDescriptorSetLayout handle) noexcept { state.table.vkDestroyDescriptorSetLayout(state.device.get(), handle, nullptr); }
void destroy (const State& state, VkPipelineLayout handle) noexcept { state.table.vkDestroyPipelineLayout(state.device.get(), handle, nullptr); }
void destroy (const State& state, VkPipeline handle) noexcept { state.table.vkDestroyPipeline(state.device.get(), handle, nullptr); }
void destroy (const State& state, VkShaderModule handle) noexcept { state.table.vkDestroyShaderModule(state.device.get(), handle, nullptr); }
void destroy (const State& state, VkDescriptorPool handle) noexcept { state.table.vkDestroyDescriptorPool(state.device.get(), handle, nullptr); }

VKAPI_ATTR VkBool32 VKAPI_CALL on_validation_message (VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
                                                      const VkDebugUtilsMessengerCallbackDataEXT*, void* errors)
{
    // Called on the thread that made the call, the device's one thread.
    if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0) ++*static_cast<std::uint64_t*>(errors);
    return VK_FALSE;
}

/// What a Vulkan two-call enumeration lists.
template <class T, class List>
std::vector<T> listed (const char* call, List&& list)
{
    std::uint32_t count = 0;
    check(call, list(&count, static_cast<T*>(nullptr)));
    std::vector<T> items(count);
    const VkResult filled = list(&count, items.data());
    if (filled != VK_INCOMPLETE) check(call, filled);  // INCOMPLETE: the list grew between the calls; the first `count` stand
    items.resize(count);
    return items;
}

bool lists (const std::vector<VkExtensionProperties>& extensions, const char* name)
{
    return std::ranges::any_of(extensions, [name](const VkExtensionProperties& extension) { return std::strcmp(extension.extensionName, name) == 0; });
}

/// Makes the instance; returns why no device can be made (no loader, no driver), or nothing.
[[nodiscard]] std::string make_instance (State& state, const VulkanDeviceDesc& desc)
{
    const VkResult loaded = volkInitialize();
    if (loaded != VK_SUCCESS) return "no Vulkan loader on this system (volkInitialize returned " + std::to_string(static_cast<std::int32_t>(loaded)) + ")";
    if (volkGetInstanceVersion() < VULKAN_VERSION) return "the Vulkan loader offers an instance below Vulkan 1.3";
    std::vector<const char*> layers;
    std::vector<const char*> extensions;
    const bool portability = lists(listed<VkExtensionProperties>("vkEnumerateInstanceExtensionProperties",
        [](std::uint32_t* count, VkExtensionProperties* items) { return vkEnumerateInstanceExtensionProperties(nullptr, count, items); }),
        PORTABILITY_ENUMERATION);
    if (portability) extensions.push_back(PORTABILITY_ENUMERATION);
    if (desc.validation) {
        const auto offered = listed<VkLayerProperties>("vkEnumerateInstanceLayerProperties",
            [](std::uint32_t* count, VkLayerProperties* items) { return vkEnumerateInstanceLayerProperties(count, items); });
        const bool has = std::ranges::any_of(offered, [](const VkLayerProperties& layer) { return std::strcmp(layer.layerName, VALIDATION_LAYER) == 0; });
        if (!has) fail(std::string("validation was asked for and ") + VALIDATION_LAYER + " is not installed");
        layers.push_back(VALIDATION_LAYER);
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    const VkApplicationInfo application{.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "Iris-HTJ2K", .apiVersion = VULKAN_VERSION};
    const VkInstanceCreateInfo info{
        .sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .flags                   = portability ? VkInstanceCreateFlags{VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR} : VkInstanceCreateFlags{0},
        .pApplicationInfo        = &application,
        .enabledLayerCount       = static_cast<std::uint32_t>(layers.size()),
        .ppEnabledLayerNames     = layers.data(),
        .enabledExtensionCount   = static_cast<std::uint32_t>(extensions.size()),
        .ppEnabledExtensionNames = extensions.data()};
    const VkResult created = vkCreateInstance(&info, nullptr, state.instance.out(state));
    // The loader returns VK_ERROR_INCOMPATIBLE_DRIVER when it finds no driver it can use (Vulkan
    // specification, vkCreateInstance), portability drivers having been asked for above.
    if (created == VK_ERROR_INCOMPATIBLE_DRIVER) return "no Vulkan driver: vkCreateInstance returned VK_ERROR_INCOMPATIBLE_DRIVER";
    check("vkCreateInstance", created);
    volkLoadInstanceOnly(state.instance.get());
    if (desc.validation) {
        const VkDebugUtilsMessengerCreateInfoEXT messenger{
            .sType           = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
            .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
            .messageType     = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT,
            .pfnUserCallback = on_validation_message,
            .pUserData       = &state.validation_errors};
        check("vkCreateDebugUtilsMessengerEXT", vkCreateDebugUtilsMessengerEXT(state.instance.get(), &messenger, nullptr, state.messenger.out(state)));
    }
    return {};
}

/// Chooses the most preferred device with Vulkan 1.3 and a compute queue; returns why none fits, or nothing.
[[nodiscard]] std::string choose_physical_device (State& state)
{
    const auto devices = listed<VkPhysicalDevice>("vkEnumeratePhysicalDevices",
        [&state](std::uint32_t* count, VkPhysicalDevice* items) { return vkEnumeratePhysicalDevices(state.instance.get(), count, items); });
    std::size_t best = PREFERENCE.size();
    for (const VkPhysicalDevice device : devices) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(device, &properties);
        const auto rank = static_cast<std::size_t>(std::ranges::find(PREFERENCE, properties.deviceType) - PREFERENCE.begin());
        if (properties.apiVersion < VULKAN_VERSION || rank >= best) continue;
        const auto families = listed<VkQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties",
            [device](std::uint32_t* count, VkQueueFamilyProperties* items) {
                vkGetPhysicalDeviceQueueFamilyProperties(device, count, items);
                return VK_SUCCESS;
            });
        const auto compute = std::ranges::find_if(families, [](const VkQueueFamilyProperties& family) { return (family.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0; });
        if (compute == families.end()) continue;
        best           = rank;
        state.physical = device;
        state.family   = static_cast<std::uint32_t>(compute - families.begin());
        state.name     = properties.deviceName;
        state.storage_buffers_max = properties.limits.maxPerStageDescriptorStorageBuffers;
    }
    if (state.physical == VK_NULL_HANDLE) {
        return "no Vulkan device: " + std::to_string(devices.size()) + " physical devices, none with Vulkan 1.3 and a compute queue";
    }
    vkGetPhysicalDeviceMemoryProperties(state.physical, &state.memory_types);
    return {};
}

void make_device (State& state)
{
    VkPhysicalDeviceVulkan13Features features13{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .synchronization2 = VK_TRUE};
    VkPhysicalDeviceVulkan12Features features12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &features13, .timelineSemaphore = VK_TRUE};
    const VkDeviceQueueCreateInfo queue{.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = state.family, .queueCount = 1, .pQueuePriorities = &QUEUE_PRIORITY};
    std::vector<const char*> extensions;
    const auto offered = listed<VkExtensionProperties>("vkEnumerateDeviceExtensionProperties",
        [&state](std::uint32_t* count, VkExtensionProperties* items) { return vkEnumerateDeviceExtensionProperties(state.physical, nullptr, count, items); });
    if (lists(offered, PORTABILITY_SUBSET)) extensions.push_back(PORTABILITY_SUBSET);
    const VkDeviceCreateInfo info{.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &features12, .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue,
                                  .enabledExtensionCount = static_cast<std::uint32_t>(extensions.size()), .ppEnabledExtensionNames = extensions.data()};
    VkDevice device = VK_NULL_HANDLE;
    check("vkCreateDevice", vkCreateDevice(state.physical, &info, nullptr, &device));
    volkLoadDeviceTable(&state.table, device);  // the table first, since the owner destroys the device through it
    *state.device.out(state) = device;
    state.table.vkGetDeviceQueue(device, state.family, 0, &state.queue);
    const VkCommandPoolCreateInfo pool{.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = state.family};
    check("vkCreateCommandPool", state.table.vkCreateCommandPool(device, &pool, nullptr, state.command_pool.out(state)));
    const VkSemaphoreTypeCreateInfo timeline{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE, .initialValue = NO_TICKET};
    const VkSemaphoreCreateInfo semaphore{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &timeline};
    check("vkCreateSemaphore", state.table.vkCreateSemaphore(device, &semaphore, nullptr, state.timeline.out(state)));
}

/// The first memory type of `allowed` with every flag of `required`, preferring one with `preferred` too.
std::uint32_t memory_type (const VkPhysicalDeviceMemoryProperties& types, std::uint32_t allowed, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred)
{
    std::optional<std::uint32_t> found;
    for (std::uint32_t type = 0; type < types.memoryTypeCount; ++type) {
        const VkMemoryPropertyFlags flags = types.memoryTypes[type].propertyFlags;
        if ((allowed & (1U << type)) == 0 || (flags & required) != required) continue;
        if ((flags & preferred) == preferred) return type;
        if (!found.has_value()) found = type;
    }
    if (!found.has_value()) fail("no memory type with property flags " + std::to_string(required) + " among the buffer's allowed types " + std::to_string(allowed));
    return *found;
}

} // namespace

// --- State ------------------------------------------------------------------------------------------

VulkanDevice_t::State::~State ()
{
    if (device.get() != VK_NULL_HANDLE) table.vkDeviceWaitIdle(device.get());  // nothing is destroyed while the GPU may use it
}

Ticket VulkanDevice_t::State::completed () const
{
    std::uint64_t value = 0;
    check("vkGetSemaphoreCounterValue", table.vkGetSemaphoreCounterValue(device.get(), timeline.get(), &value));
    return value;
}

void VulkanDevice_t::State::release_completed ()
{
    const Ticket done = completed();
    for (BufferSlot& slot : buffers) {
        if (slot.retired && slot.used <= done) slot = BufferSlot{};
    }
    for (PipelineSlot& slot : pipelines) {
        if (slot.retired && slot.used <= done) slot = PipelineSlot{};
    }
    for (std::size_t at = 0; at < submissions.size(); ++at) {
        Submission& submission = submissions[at];
        if (submission.ticket > done || open == at) continue;
        for (const std::uint32_t slot : submission.staging) buffers[slot] = BufferSlot{};
        submission.staging.clear();
    }
}

std::uint32_t VulkanDevice_t::State::make_buffer (std::uint32_t bytes, Memory memory, VkBufferUsageFlags usage)
{
    BufferSlot made{.live = true};
    const VkBufferCreateInfo info{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes, .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    check("vkCreateBuffer", table.vkCreateBuffer(device.get(), &info, nullptr, made.buffer.out(*this)));
    VkMemoryRequirements needs{};
    table.vkGetBufferMemoryRequirements(device.get(), made.buffer.get(), &needs);
    const bool host = memory == Memory::HOST_COHERENT;
    const VkMemoryPropertyFlags required  = host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) : VkMemoryPropertyFlags{0};
    const VkMemoryPropertyFlags preferred = host ? required | VK_MEMORY_PROPERTY_HOST_CACHED_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const VkMemoryAllocateInfo allocation{.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = needs.size,
                                          .memoryTypeIndex = memory_type(memory_types, needs.memoryTypeBits, required, preferred)};
    check("vkAllocateMemory", table.vkAllocateMemory(device.get(), &allocation, nullptr, made.memory.out(*this)));
    check("vkBindBufferMemory", table.vkBindBufferMemory(device.get(), made.buffer.get(), made.memory.get(), 0));
    if (host) {
        void* mapped = nullptr;
        check("vkMapMemory", table.vkMapMemory(device.get(), made.memory.get(), 0, VK_WHOLE_SIZE, 0, &mapped));
        made.mapped = static_cast<std::byte*>(mapped);  // unmapped when its memory is freed
    }
    const auto free = std::ranges::find_if(buffers, [](const BufferSlot& slot) { return !slot.live; });
    const auto slot = static_cast<std::uint32_t>(free - buffers.begin());
    if (free == buffers.end()) buffers.emplace_back();
    buffers[slot] = std::move(made);
    return slot;
}

VulkanDevice_t::State::Submission& VulkanDevice_t::State::recording ()
{
    if (open.has_value()) return submissions[*open];
    release_completed();
    const Ticket done = completed();
    auto reusable = std::ranges::find_if(submissions, [done](const Submission& submission) { return submission.ticket <= done; });
    if (reusable == submissions.end()) {
        Submission made;
        const VkCommandBufferAllocateInfo info{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = command_pool.get(),
                                               .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
        check("vkAllocateCommandBuffers", table.vkAllocateCommandBuffers(device.get(), &info, &made.commands));
        submissions.push_back(std::move(made));
        reusable = submissions.end() - 1;
    }
    Submission& submission = *reusable;
    for (const Owned<VkDescriptorPool>& pool : submission.pools) check("vkResetDescriptorPool", table.vkResetDescriptorPool(device.get(), pool.get(), 0));
    submission.pool         = 0;
    submission.sets_in_pool = 0;
    check("vkResetCommandBuffer", table.vkResetCommandBuffer(submission.commands, 0));
    const VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    check("vkBeginCommandBuffer", table.vkBeginCommandBuffer(submission.commands, &begin));
    submission.ticket = next_ticket;
    open = static_cast<std::size_t>(reusable - submissions.begin());
    return submission;
}

VkDescriptorSet VulkanDevice_t::State::descriptor_set (Submission& submission, VkDescriptorSetLayout layout)
{
    if (submission.sets_in_pool == SETS_A_POOL) {
        ++submission.pool;
        submission.sets_in_pool = 0;
    }
    if (submission.pool == submission.pools.size()) {
        const VkDescriptorPoolSize size{.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = SETS_A_POOL * BUFFERS_MAX};
        const VkDescriptorPoolCreateInfo info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = SETS_A_POOL, .poolSizeCount = 1, .pPoolSizes = &size};
        Owned<VkDescriptorPool> pool;
        check("vkCreateDescriptorPool", table.vkCreateDescriptorPool(device.get(), &info, nullptr, pool.out(*this)));
        submission.pools.push_back(std::move(pool));
    }
    const VkDescriptorSetAllocateInfo info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = submission.pools[submission.pool].get(),
                                           .descriptorSetCount = 1, .pSetLayouts = &layout};
    VkDescriptorSet set = VK_NULL_HANDLE;
    check("vkAllocateDescriptorSets", table.vkAllocateDescriptorSets(device.get(), &info, &set));
    ++submission.sets_in_pool;
    return set;
}

void VulkanDevice_t::State::barrier (VkCommandBuffer commands, VkPipelineStageFlags2 after, VkAccessFlags2 written) const
{
    const VkMemoryBarrier2 memory{.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                                  .srcStageMask  = after,
                                  .srcAccessMask = written,
                                  .dstStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
                                  .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT};
    const VkDependencyInfo dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &memory};
    table.vkCmdPipelineBarrier2(commands, &dependency);
}

// --- Resources --------------------------------------------------------------------------------------

VulkanDevice_t::Resource::Resource (VulkanDevice device, Kind kind, std::uint32_t slot) noexcept
    : _device(std::move(device)), _kind(kind), _slot(slot) {}

VulkanDevice_t::Resource::Resource (Resource&& other) noexcept
    : _device(std::move(other._device)), _kind(other._kind), _slot(other._slot) {}

VulkanDevice_t::Resource& VulkanDevice_t::Resource::operator= (Resource&& other) noexcept
{
    if (this == &other) return *this;
    retire();
    _device = std::move(other._device);
    _kind   = other._kind;
    _slot   = other._slot;
    return *this;
}

VulkanDevice_t::Resource::~Resource () { retire(); }

void VulkanDevice_t::Resource::retire () noexcept
{
    if (_device == nullptr) return;  // moved from
    State& state = *_device->_state;
    switch (_kind) {
        case Kind::BUFFER:   state.buffers[_slot].retired = true; break;
        case Kind::PIPELINE: state.pipelines[_slot].retired = true; break;
    }
    _device.reset();  // last of all: the device may go with it, freeing the slot
}

// --- The device -------------------------------------------------------------------------------------

namespace {
/// Fails unless `buffer` was made by `device`.
void require_own (const VulkanDevice_t& device, const VulkanDevice_t::Buffer& buffer, const VulkanDevice& owner)
{
    if (owner.get() != &device) fail("a buffer of " + std::to_string(buffer.bytes()) + " bytes made by another device");
}
} // namespace

Result create_vulkan_device (const VulkanDeviceDesc& desc, VulkanDevice& device) noexcept
{
    std::string absent;
    const Result made = guarded("create_vulkan_device", [&desc, &device, &absent] {
        device.reset();
        auto state = std::make_unique<VulkanDevice_t::State>();  // frees what is made so far if a step throws
        absent = make_instance(*state, desc);
        if (absent.empty()) absent = choose_physical_device(*state);
        if (!absent.empty()) return;
        make_device(*state);
        state->lost.reserve(LOST_REASON_RESERVE);
        device = std::make_shared<VulkanDevice_t>(VulkanDevice_t::Key{}, std::move(state));
    });
    if (made.failed() || absent.empty()) return made;
    return Result::warning(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT, "create_vulkan_device: " + absent + "; no device made");
}

VulkanDevice_t::VulkanDevice_t (Key, std::unique_ptr<State> state) noexcept : _state(std::move(state)) {}

VulkanDevice_t::~VulkanDevice_t () = default;

Result VulkanDevice_t::create_pipeline (const PipelineDesc& desc, std::optional<Pipeline>& pipeline) noexcept
{
    return guarded("create_pipeline", [this, &desc, &pipeline] {
        State& state = *_state;
        state.check_alive();
        if (desc.spirv.empty() || desc.entry.empty()) {
            fail("a pipeline of " + std::to_string(desc.spirv.size()) + " SPIR-V words and an entry point of " + std::to_string(desc.entry.size()) + " characters");
        }
        const std::uint32_t buffers_max = std::min(BUFFERS_MAX, state.storage_buffers_max);
        if (desc.buffers > buffers_max) fail("a pipeline of " + std::to_string(desc.buffers) + " buffers, past this device's " + std::to_string(buffers_max));
        if (desc.push_constant_bytes > PUSH_CONSTANT_BYTES_MAX || desc.push_constant_bytes % WORD_BYTES != 0) {
            fail("a pipeline of " + std::to_string(desc.push_constant_bytes) + " push-constant bytes, not whole words up to " + std::to_string(PUSH_CONSTANT_BYTES_MAX));
        }
        State::PipelineSlot made{.buffers = desc.buffers, .push_constant_bytes = desc.push_constant_bytes, .live = true};
        std::array<VkDescriptorSetLayoutBinding, BUFFERS_MAX> bindings{};
        for (std::uint32_t at = 0; at < desc.buffers; ++at) {
            bindings[at] = {.binding = FIRST_BUFFER_BINDING + at, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                            .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
        }
        const VkDescriptorSetLayoutCreateInfo sets{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = desc.buffers, .pBindings = bindings.data()};
        check("vkCreateDescriptorSetLayout", state.table.vkCreateDescriptorSetLayout(state.device.get(), &sets, nullptr, made.sets.out(state)));
        const VkPushConstantRange push{.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = desc.push_constant_bytes};
        const VkDescriptorSetLayout set_layout = made.sets.get();
        const VkPipelineLayoutCreateInfo layout{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &set_layout,
                                                .pushConstantRangeCount = desc.push_constant_bytes > 0 ? 1U : 0U, .pPushConstantRanges = &push};
        check("vkCreatePipelineLayout", state.table.vkCreatePipelineLayout(state.device.get(), &layout, nullptr, made.layout.out(state)));
        Owned<VkShaderModule> module;  // the pipeline keeps what it needs of it
        const VkShaderModuleCreateInfo code{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = desc.spirv.size_bytes(), .pCode = desc.spirv.data()};
        check("vkCreateShaderModule", state.table.vkCreateShaderModule(state.device.get(), &code, nullptr, module.out(state)));
        const std::string entry(desc.entry);  // Vulkan reads it null-terminated
        const VkComputePipelineCreateInfo info{
            .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage  = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module.get(), .pName = entry.c_str()},
            .layout = made.layout.get()};
        check("vkCreateComputePipelines", state.table.vkCreateComputePipelines(state.device.get(), VK_NULL_HANDLE, 1, &info, nullptr, made.pipeline.out(state)));
        const auto free = std::ranges::find_if(state.pipelines, [](const State::PipelineSlot& slot) { return !slot.live; });
        const auto slot = static_cast<std::uint32_t>(free - state.pipelines.begin());
        if (free == state.pipelines.end()) state.pipelines.emplace_back();
        state.pipelines[slot] = std::move(made);
        pipeline.emplace(Pipeline(shared_from_this(), slot));
    });
}

Result VulkanDevice_t::create_buffer (const BufferDesc& desc, std::optional<Buffer>& buffer) noexcept
{
    return guarded("create_buffer", [this, &desc, &buffer] {
        _state->check_alive();
        if (desc.bytes == 0 || desc.bytes % WORD_BYTES != 0) fail("a buffer of " + std::to_string(desc.bytes) + " bytes, not a positive number of whole words");
        constexpr VkBufferUsageFlags USAGE = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        const std::uint32_t slot = _state->make_buffer(desc.bytes, desc.memory, USAGE);
        buffer.emplace(Buffer(shared_from_this(), slot, desc.bytes, desc.memory));
    });
}

Result VulkanDevice_t::write_buffer (const Buffer& buffer, std::size_t offset, std::span<const std::byte> bytes) noexcept
{
    return guarded("write_buffer", [this, &buffer, offset, bytes] {
        State& state = *_state;
        state.check_alive();
        require_own(*this, buffer, buffer._device);
        if (bytes.empty() || bytes.size() % WORD_BYTES != 0 || offset % WORD_BYTES != 0 || offset + bytes.size() > buffer.bytes()) {
            fail(std::to_string(bytes.size()) + " bytes at offset " + std::to_string(offset) + " of a buffer of " + std::to_string(buffer.bytes()) +
                 " bytes: not whole words inside it");
        }
        State::Submission& submission = state.recording();
        const std::uint32_t staging = state.make_buffer(static_cast<std::uint32_t>(bytes.size()), Memory::HOST_COHERENT, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        submission.staging.push_back(staging);
        std::memcpy(state.buffers[staging].mapped, bytes.data(), bytes.size());
        const VkBufferCopy region{.srcOffset = 0, .dstOffset = offset, .size = bytes.size()};
        state.table.vkCmdCopyBuffer(submission.commands, state.buffers[staging].buffer.get(), state.buffers[buffer._slot].buffer.get(), 1, &region);
        state.barrier(submission.commands, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        state.buffers[buffer._slot].used = submission.ticket;
    });
}

Result VulkanDevice_t::copy_buffer (const Buffer& from, const Buffer& to) noexcept
{
    return guarded("copy_buffer", [this, &from, &to] {
        State& state = *_state;
        state.check_alive();
        require_own(*this, from, from._device);
        require_own(*this, to, to._device);
        if (&from == &to || from._slot == to._slot) fail("a copy of a buffer of " + std::to_string(from.bytes()) + " bytes onto itself");
        if (to.bytes() < from.bytes()) fail("a copy of " + std::to_string(from.bytes()) + " bytes into a buffer of " + std::to_string(to.bytes()));
        State::Submission& submission = state.recording();
        const VkBufferCopy region{.srcOffset = 0, .dstOffset = 0, .size = from.bytes()};
        state.table.vkCmdCopyBuffer(submission.commands, state.buffers[from._slot].buffer.get(), state.buffers[to._slot].buffer.get(), 1, &region);
        state.barrier(submission.commands, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        state.buffers[from._slot].used = submission.ticket;
        state.buffers[to._slot].used   = submission.ticket;
    });
}

Result VulkanDevice_t::dispatch (const Dispatch<VulkanDevice_t>& dispatch) noexcept
{
    return guarded("dispatch", [this, &dispatch] {
        State& state = *_state;
        state.check_alive();
        if (dispatch.pipeline._device.get() != this) fail("a pipeline made by another device");
        State::PipelineSlot& pipeline = state.pipelines[dispatch.pipeline._slot];
        if (dispatch.buffers.size() != pipeline.buffers) {
            fail(std::to_string(dispatch.buffers.size()) + " buffers for a pipeline that binds " + std::to_string(pipeline.buffers));
        }
        for (std::size_t at = 0; at < dispatch.buffers.size(); ++at) {
            if (dispatch.buffers[at] == nullptr) fail("no buffer at binding " + std::to_string(FIRST_BUFFER_BINDING + at));
            require_own(*this, *dispatch.buffers[at], dispatch.buffers[at]->_device);
        }
        if (dispatch.push_constants.size() != pipeline.push_constant_bytes) {
            fail(std::to_string(dispatch.push_constants.size()) + " push-constant bytes for a pipeline of " + std::to_string(pipeline.push_constant_bytes));
        }
        for (std::size_t axis = 0; axis < dispatch.groups.size(); ++axis) {
            if (dispatch.groups[axis] >= 1 && dispatch.groups[axis] <= WORKGROUPS_MAX) continue;
            fail(std::to_string(dispatch.groups[axis]) + " workgroups along axis " + std::to_string(axis) + ", outside 1 to " + std::to_string(WORKGROUPS_MAX));
        }
        State::Submission& submission = state.recording();
        const VkDescriptorSet set = state.descriptor_set(submission, pipeline.sets.get());
        std::array<VkDescriptorBufferInfo, BUFFERS_MAX> described{};
        std::array<VkWriteDescriptorSet, BUFFERS_MAX> writes{};
        for (std::uint32_t at = 0; at < pipeline.buffers; ++at) {
            State::BufferSlot& bound = state.buffers[dispatch.buffers[at]->_slot];
            bound.used    = submission.ticket;
            described[at] = {.buffer = bound.buffer.get(), .offset = 0, .range = VK_WHOLE_SIZE};
            writes[at]    = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = FIRST_BUFFER_BINDING + at,
                             .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &described[at]};
        }
        state.table.vkUpdateDescriptorSets(state.device.get(), pipeline.buffers, writes.data(), 0, nullptr);
        state.table.vkCmdBindPipeline(submission.commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline.get());
        state.table.vkCmdBindDescriptorSets(submission.commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout.get(), 0, 1, &set, 0, nullptr);
        if (!dispatch.push_constants.empty()) {
            state.table.vkCmdPushConstants(submission.commands, pipeline.layout.get(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                           static_cast<std::uint32_t>(dispatch.push_constants.size()), dispatch.push_constants.data());
        }
        state.table.vkCmdDispatch(submission.commands, dispatch.groups[0], dispatch.groups[1], dispatch.groups[2]);
        state.barrier(submission.commands, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        pipeline.used = submission.ticket;
    });
}

Result VulkanDevice_t::submit (Ticket& ticket) noexcept
{
    return guarded("submit", [this, &ticket] {
        State& state = *_state;
        state.check_alive();
        if (!state.open.has_value()) {
            ticket = state.last_submitted;
            return;
        }
        State::Submission& submission = state.submissions[*state.open];
        state.open.reset();
        check("vkEndCommandBuffer", state.table.vkEndCommandBuffer(submission.commands));
        const VkCommandBufferSubmitInfo commands{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = submission.commands};
        const VkSemaphoreSubmitInfo signal{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = state.timeline.get(), .value = submission.ticket,
                                           .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
        const VkSubmitInfo2 info{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &commands,
                                 .signalSemaphoreInfoCount = 1, .pSignalSemaphoreInfos = &signal};
        check("vkQueueSubmit2", state.table.vkQueueSubmit2(state.queue, 1, &info, VK_NULL_HANDLE));
        state.last_submitted = submission.ticket;
        ++state.next_ticket;
        ticket = state.last_submitted;
    });
}

bool VulkanDevice_t::is_complete (Ticket ticket) noexcept
{
    if (!_state->lost.empty()) return false;
    try {
        return _state->completed() >= ticket;
    } catch (const Failure&) {
        _state->lost = "a read of the device's progress failed";  // reported by the next call that returns a Result
        return false;
    }
}

void VulkanDevice_t::poll () noexcept
{
    try {
        if (_state->lost.empty()) _state->release_completed();
    } catch (const Failure&) {
        _state->lost = "a read of the device's progress failed";  // reported by the next call that returns a Result
    }
}

Result VulkanDevice_t::mapped (const Buffer& buffer, std::span<const std::byte>& bytes) noexcept
{
    return guarded("mapped", [this, &buffer, &bytes] {
        _state->check_alive();
        require_own(*this, buffer, buffer._device);
        if (buffer.memory() != Memory::HOST_COHERENT) fail("a device-local buffer of " + std::to_string(buffer.bytes()) + " bytes, which the host cannot read");
        bytes = std::span<const std::byte>(_state->buffers[buffer._slot].mapped, buffer.bytes());
    });
}

Result VulkanDevice_t::flush (std::chrono::nanoseconds bound) noexcept
{
    return guarded("flush", [this, bound] {
        State& state = *_state;
        state.check_alive();
        const VkSemaphore timeline = state.timeline.get();
        const VkSemaphoreWaitInfo wait{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, .semaphoreCount = 1, .pSemaphores = &timeline,
                                       .pValues = &state.last_submitted};
        const VkResult waited = state.table.vkWaitSemaphores(state.device.get(), &wait, static_cast<std::uint64_t>(std::max(bound.count(), std::int64_t{0})));
        if (waited == VK_TIMEOUT) fail("ticket " + std::to_string(state.last_submitted) + " not complete after " + std::to_string(bound.count()) + " ns");
        check("vkWaitSemaphores", waited);
        state.release_completed();
    });
}

std::string_view VulkanDevice_t::name () const noexcept { return _state->name; }

std::uint64_t VulkanDevice_t::validation_errors () const noexcept { return _state->validation_errors; }

} // namespace Htj2k
} // namespace Iris
