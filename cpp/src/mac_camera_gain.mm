#include "mac_camera_gain.h"

#import <AVFoundation/AVFoundation.h>
#include <IOKit/IOCFPlugIn.h>
#include <IOKit/usb/IOUSBLib.h>

#include <cstring>
#include <stdexcept>
#include <string>

using std::runtime_error;
using std::to_string;

namespace {

using UsbDevice = IOUSBDeviceInterface**;
constexpr UInt16 logitech = 0x046d;
constexpr UInt16 c270 = 0x0825;

// Follow the device ordering used by OpenCV's macOS AVFoundation backend.
// The two C270s have identical names, so we need the full device ID.
NSString* camera_id(int index) {
    NSArray* devices = [[AVCaptureDevice devicesWithMediaType:AVMediaTypeVideo]
        arrayByAddingObjectsFromArray:[AVCaptureDevice devicesWithMediaType:AVMediaTypeMuxed]];
    NSSortDescriptor* by_id = [NSSortDescriptor sortDescriptorWithKey:@"uniqueID" ascending:YES];
    NSArray<AVCaptureDevice*>* sorted = [devices sortedArrayUsingDescriptors:@[by_id]];

    if (index < 0 || static_cast<NSUInteger>(index) >= sorted.count) {
        throw runtime_error("No camera at index " + to_string(index));
    }

    return sorted[index].uniqueID;
}

// The plug-in is only needed to obtain the USB interface. Each has its own lifetime.
UsbDevice usb_interface(io_service_t service) {
    IOCFPlugInInterface** plugin = nullptr;
    SInt32 score = 0;
    auto result = IOCreatePlugInInterfaceForService(service, kIOUSBDeviceUserClientTypeID,
                                                    kIOCFPlugInInterfaceID, &plugin, &score);
    if (result != kIOReturnSuccess || !plugin) {
        return nullptr;
    }

    UsbDevice device = nullptr;
    // QueryInterface fills in device, which we can keep after releasing the plug-in.
    (*plugin)->QueryInterface(plugin, CFUUIDGetUUIDBytes(kIOUSBDeviceInterfaceID),
                              reinterpret_cast<LPVOID*>(&device));
    (*plugin)->Release(plugin);
    return device;
}

// Match the USB port as well as the vendor and product. Never guess from the index.
UsbDevice find_camera(NSString* expected_id) {
    io_iterator_t devices = IO_OBJECT_NULL;
    auto result = IOServiceGetMatchingServices(kIOMainPortDefault,
                                               IOServiceMatching(kIOUSBDeviceClassName), &devices);
    if (result != kIOReturnSuccess) {
        throw runtime_error("Could not enumerate USB cameras.");
    }

    UsbDevice match = nullptr;
    while (io_service_t service = IOIteratorNext(devices)) {
        io_name_t name{};
        IORegistryEntryGetName(service, name);
        UsbDevice device = strstr(name, "C270") ? usb_interface(service) : nullptr;
        IOObjectRelease(service);

        if (!device) {
            continue;
        }

        UInt16 vendor = 0;
        UInt16 product = 0;
        UInt32 location = 0;
        (*device)->GetDeviceVendor(device, &vendor);
        (*device)->GetDeviceProduct(device, &product);
        (*device)->GetLocationID(device, &location);

        // Rebuild the ID in the same format as camera_id(): port location followed
        // by four hex digits each for the vendor and product.
        NSString* identifier = [NSString stringWithFormat:@"0x%x%04x%04x", location, vendor, product];
        if (vendor == logitech && product == c270 && location && [identifier isEqualToString:expected_id]) {
            match = device;
            break;
        }

        (*device)->Release(device);
    }

    IOObjectRelease(devices);
    if (!match) {
        throw runtime_error("Cannot match this camera to a supported Logitech C270 USB port.");
    }
    return match;
}

// USB Video Class controls on the C270's video control interface (interface 0).
// The unit tells us which part of the camera to address. The selector picks
// a setting on that unit, and bytes tells us how much data to send or read.
struct Control {
    UInt8 unit;
    UInt8 selector;
    UInt16 bytes;
};

constexpr Control exposure_mode{1, 2, 1};
constexpr Control exposure_time{1, 4, 4};
constexpr Control gain_control{2, 4, 2};
constexpr int manual_mode = 1;
constexpr int aperture_priority = 8;

class MacCameraGain final : public GainDevice {
public:
    explicit MacCameraGain(UsbDevice device) : device(device) {}

    // A copy would try to release the same USB interface a second time.
    MacCameraGain(const MacCameraGain&) = delete;
    MacCameraGain& operator=(const MacCameraGain&) = delete;

    ~MacCameraGain() override {
        (*device)->Release(device);
    }

    // Read the current settings so we can restore them after adjusting gain.
    CameraSettings settings() const override {
        int mode = read(exposure_mode);
        if (mode != manual_mode && mode != aperture_priority) {
            throw runtime_error("Unsupported exposure mode. Camera settings left alone.");
        }

        int exposure = read(exposure_time);
        int gain = read(gain_control);
        if (exposure < 1 || exposure > 10000 || gain < 0 || gain > 255) {
            throw runtime_error("Unexpected C270 exposure or gain.");
        }

        // In aperture priority the camera chooses the exposure time.
        // Convert the camera's 100-microsecond units to microseconds for the caller.
        return {mode == aperture_priority, exposure * 100, gain};
    }

    // Switching modes can change the exposure time. Keep the original value.
    void set_manual_exposure(int exposure_us) override {
        write(exposure_mode, manual_mode);
        if (read(exposure_mode) != manual_mode) {
            throw runtime_error("Could not switch the C270 to manual exposure.");
        }

        if (read(exposure_time) != exposure_us / 100) {
            write(exposure_time, exposure_us / 100);
        }
        if (read(exposure_time) * 100 != exposure_us) {
            throw runtime_error("Could not preserve the original exposure.");
        }
    }

    // Set how much the camera amplifies the image signal.
    void set_gain(int gain) override {
        if (gain < 0 || gain > 255) {
            throw std::invalid_argument("C270 gain must be between 0 and 255.");
        }
        write(gain_control, gain);
    }

    // Restore gain before handing control back to the camera's automatic mode.
    bool restore(const CameraSettings& original) noexcept override {
        for (int attempt = 0; attempt < 3; ++attempt) {
            try {
                if (read(exposure_mode) == manual_mode) {
                    if (read(exposure_time) * 100 != original.exposure_us) {
                        write(exposure_time, original.exposure_us / 100);
                    }
                    if (read(gain_control) != original.gain) {
                        set_gain(original.gain);
                    }
                }
            } catch (const std::exception&) {
                // Even if a gain write failed, try to restore the original mode.
            }

            try {
                int mode = original.automatic_exposure ? aperture_priority : manual_mode;
                if (read(exposure_mode) != mode) {
                    write(exposure_mode, mode);
                }

                // Read everything back because switching modes can change the exposure.
                auto actual = settings();
                if (actual.automatic_exposure == original.automatic_exposure &&
                    actual.exposure_us == original.exposure_us && actual.gain == original.gain) {
                    return true;
                }
            } catch (const std::exception&) {
                // A disconnected device will fail all three attempts.
            }
        }
        return false;
    }

private:
    UsbDevice device;

    int read(Control control) const {
        return transfer(control, true, 0);
    }

    void write(Control control, int value) {
        transfer(control, false, value);
    }

    // Send one USB request to read or change a camera setting.
    int transfer(Control control, bool reading, UInt32 value) const {
        IOUSBDevRequest request{};
        request.bmRequestType = reading ? 0xa1 : 0x21;
        request.bRequest = reading ? 0x81 : 0x01;  // GET_CUR or SET_CUR
        // Shifting by 8 puts each ID in the high byte. The low byte of
        // wIndex stays zero to select the C270's video control interface.
        request.wIndex = control.unit << 8;
        request.wValue = control.selector << 8;
        request.wLength = control.bytes;
        // For a write, value holds the setting to send. For a read, the
        // USB driver fills in the same variable with the camera's reply.
        request.pData = &value;

        auto result = (*device)->DeviceRequest(device, &request);
        if (result != kIOReturnSuccess || (reading && request.wLenDone != control.bytes)) {
            throw runtime_error("USB request failed for C270 unit " + to_string(control.unit) +
                                ", selector " + to_string(control.selector));
        }
        return static_cast<int>(value);
    }
};

}  // namespace

// Find the USB device for OpenCV's camera index and give the caller ownership of it.
std::unique_ptr<GainDevice> open_mac_camera_gain(int index) {
    // Release temporary Objective-C objects when we leave this block.
    @autoreleasepool {
        return std::make_unique<MacCameraGain>(find_camera(camera_id(index)));
    }
}
