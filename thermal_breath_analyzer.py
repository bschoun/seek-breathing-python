import numpy as np
import cv2
from scipy.signal import find_peaks
from common import *

class ThermalBreathAnalyzer:
    def __init__(self, fps=27.0, width=320, height=240, temp_threshold_offset=1.5, window=1.0, mask=None):
        """
        fps: Camera frame rate
        width: Width of the camera frame
        height: Height of the camera frame
        temp_threshold_offset: Degrees above ambient to consider 'active heated pixel'
        mask: An image used to mask the input data
        """
        self.fps = fps
        self.dt = 1.0 / fps
        self.temp_offset = temp_threshold_offset
        self.window = window * self.fps
        self.mask = mask
        if self.mask is None:
            self.mask = np.full((height, width, 1), 255, dtype=np.uint8)

        # Keep a history of 1 second
        self.mean_temps = []
        self.max_temps = []
        self.spatial_areas = []

    def process_new_frame(self, frame, ambient_temp):
        
        active_thresh = ambient_temp + self.temp_offset
        frame_m = frame[np.where(self.mask == 255)]
        self.mean_temps.append(np.mean(frame_m))
        self.max_temps.append(np.max(frame_m))
        
        # Binary mask of heated region
        _, thresh_mask = cv2.threshold(
            frame.astype(np.float32), 
            active_thresh, 
            255, 
            cv2.THRESH_BINARY
        )
        self.spatial_areas.append(np.count_nonzero(thresh_mask))

        if len(self.mean_temps) > self.window:
            self.mean_temps.pop(0)
            self.max_temps.pop(0)
            self.spatial_areas.pop(0)

        if len(self.mean_temps) >= 2:

            dT_dt = np.gradient(self.mean_temps, self.dt)
            d2T_dt2 = np.gradient(dT_dt, self.dt)

            # Step 3: Detect Onset, Peak, and End of Exhale
            onset_idx, peak_idx, end_idx = self._locate_breath_boundaries(self.mean_temps, dT_dt, d2T_dt2)

            if onset_idx is None or peak_idx is None or end_idx is None:
                return None # No valid complete breath cycle detected

            times = np.arange(len(self.mean_temps)) * self.dt

            # Step 4: Extract Feature Vector for ML Classification
            features = self._extract_features(
                times, self.mean_temps, self.max_temps, self.spatial_areas, 
                dT_dt, onset_idx, peak_idx, end_idx
            )
            return features

    def _locate_breath_boundaries(self, mean_temps, dT_dt, d2T_dt2):
        # Peak is where max temp occurs during exhale
        peak_idx = np.argmax(mean_temps)
        
        # Onset: Last positive derivative inflection point before peak
        positive_slopes = np.where(dT_dt[:peak_idx] > 0.1)[0]
        if len(positive_slopes) == 0:
            return None, None, None
        onset_idx = positive_slopes[0]

        # End of Exhale: Point post-peak where deceleration of cooling hits local minimum
        # (Inflection point where thermal dissipation takes over active breath)
        post_peak_dT = dT_dt[peak_idx:]
        post_peak_d2T = d2T_dt2[peak_idx:]
        
        # Find where cooling rate stops accelerating downward and levels off
        zero_crossings = np.where(np.diff(np.sign(post_peak_d2T)) > 0)[0]
        if len(zero_crossings) > 0:
            end_idx = peak_idx + zero_crossings[0]
        else:
            end_idx = len(mean_temps) - 1

        return onset_idx, peak_idx, end_idx

    def _extract_features(self, times, mean_temps, max_temps, areas, dT_dt, onset, peak, end):
        # 1. Temporal durations
        rise_time = times[peak] - times[onset]
        decay_time = times[end] - times[peak]
        total_duration = times[end] - times[onset]

        # 2. Thermal metrics
        temp_rise = mean_temps[peak] - mean_temps[onset]
        max_dT_dt = np.max(dT_dt[onset:peak]) # Peak heating rate

        # 3. Spatial characteristics at peak heat
        peak_spatial_area = areas[peak]
        peak_max_temp = max_temps[peak]
        
        # Thermal Dispersion Ratio (High for Gale, Low for Waft)
        # Ratio of concentrated peak temp to overall heated footprint size
        spatial_density_ratio = peak_max_temp / (peak_spatial_area + 1e-5)

        # 4. Energy Integral (Area under Temperature-Time curve during active breath)
        energy_integral = np.trapz(mean_temps[onset:end] - mean_temps[onset], times[onset:end])

        return {
            "rise_time_sec": rise_time,
            "decay_time_sec": decay_time,
            "total_duration_sec": total_duration,
            "temp_rise_celsius": temp_rise,
            "max_heating_rate_c_per_sec": max_dT_dt,
            "peak_area_pixels": peak_spatial_area,
            "spatial_density_ratio": spatial_density_ratio,
            "energy_integral": energy_integral
        }

def mask_data(data, mask):
    """
    Masks the data.

    Args:
        data (np.array): Thermal data
    """
    # Mask the image
    result = cv2.bitwise_and(data, data, mask=mask)

    return result

# --- Example Usage with Simulated Thermal Data ---
if __name__ == "__main__":

    import matplotlib.pyplot as plt
    feature_timestamps = []
    rise_time_sec_vals = []
    decay_time_sec_vals = []
    total_duration_sec_vals = []
    temp_rise_celsius_val = []
    max_heating_rate_c_per_sec_vals = []
    peak_area_pixels_vals = []
    spatial_density_ratio_vals = []
    energy_integral_vals = []


    f = "data/data_final/center_gale1"
    # Load the data
    frames, timestamps, exhaling_data = load_data(f + ".npz")
        
    FPS = 27
    HEIGHT, WIDTH = 240, 320
    RADIUS = 140
    #AMBIENT = 22.0 # 22°C room temp
    AMBIENT = 0.0 # This is after normalization (removing min)

    # Generated mask
    mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    cv2.circle(mask, (int(WIDTH/2), int(HEIGHT/2)), RADIUS, 255, thickness=-1)

    analyzer = ThermalBreathAnalyzer(fps=FPS, width=WIDTH, height=HEIGHT, temp_threshold_offset=1.0, mask=mask)
   
    for i, img in enumerate(frames):
        img = mask_data(img, mask)
        img -= np.min(img[mask > 0])

        '''display = scale_image(img, 22, 30)
        cv2.imshow("test", display)
        # Break loop if 'q' key is pressed (handles window events)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break'''

        features = analyzer.process_new_frame(img, ambient_temp=AMBIENT)

        if features:
            feature_timestamps.append(timestamps[i])
            rise_time_sec_vals.append(features['rise_time_sec'])
            decay_time_sec_vals.append(features['decay_time_sec'])
            total_duration_sec_vals.append(features['total_duration_sec'])
            temp_rise_celsius_val.append(features['temp_rise_celsius'])
            max_heating_rate_c_per_sec_vals.append(features['max_heating_rate_c_per_sec'])
            peak_area_pixels_vals.append(features['peak_area_pixels'])
            spatial_density_ratio_vals.append(features['spatial_density_ratio'])
            energy_integral_vals.append(features['energy_integral'])

            print("Extracted Time-Series Features for ML:")
            for key, val in features.items():
                print(f"  {key}: {val:.4f}")

    #plt.plot(feature_timestamps, rise_time_sec_vals, label='rise')
    #plt.plot(feature_timestamps, decay_time_sec_vals, label='decay')
    #plt.plot(feature_timestamps, temp_rise_celsius_val, label='rise')
    #plt.plot(feature_timestamps, max_heating_rate_c_per_sec_vals, label='max_heating_rate_c_per_sec')
    #plt.plot(feature_timestamps, peak_area_pixels_vals, label='peak_area_pixels')
    plt.plot(feature_timestamps, spatial_density_ratio_vals, label='spatial_density_ratio')
    #plt.plot(feature_timestamps, energy_integral_vals, label='energy_integral')
    plt.show()