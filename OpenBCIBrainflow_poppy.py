import time
import numpy as np
from scipy.signal import butter, lfilter, iirnotch
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
from pypot.creatures import PoppyErgoJr

# --- DSP Constants ---
FS = 200.0  
NYQ = 0.5 * FS

# 1. High-pass Filter (10 Hz) to remove DC offset
b_high, a_high = butter(4, 10.0 / NYQ, btype='high')
# 2. 50 Hz Notch Filter
b_notch, a_notch = iirnotch(50.0 / NYQ, 30.0)
# 3. Bandpass Filter (20-80 Hz) to isolate muscle activity
b_band, a_band = butter(4, [20.0 / NYQ, 80.0 / NYQ], btype='band')
# 4. Low-pass Filter (5 Hz cutoff) - faster for real-time control
b_low, a_low = butter(4, 5.0 / NYQ, btype='low')

poppy = PoppyErgoJr(camera = 'dummy')

def get_emg_envelope(raw_data_chunk):
    """Processes a chunk of raw EMG data and returns the smoothed linear envelope."""
    highpassed = lfilter(b_high, a_high, raw_data_chunk)
    notched = lfilter(b_notch, a_notch, highpassed)
    bandpassed = lfilter(b_band, a_band, notched)
    rectified = np.abs(bandpassed)
    smoothed_envelope = lfilter(b_low, a_low, rectified)
    
    return smoothed_envelope

def calibrateJoints():
    '''Set all joints to a moderate speed for smooth movement'''
    for m in poppy.motors:
        time.sleep(0.5)
        m.moving_speed = 80
    time.sleep(2)

def sleepJoints():
    '''Make all joints compliant so they do not overheat while idle'''
    for m in poppy.motors:
        time.sleep(0.5)
        m.compliant = True
    time.sleep(1)
    

def wakeUpJoints():
    '''Make all joints not compliant so they can be controlled'''
    for m in poppy.motors:
        time.sleep(0.5)
        m.compliant = False
    time.sleep(1)

def startingPosition():
    """Move all joints to the starting position (0 degrees)"""
    for m in poppy.motors:
        time.sleep(0.5)
        m.goal_position = 0
    time.sleep(1)

def resetPosition():
    poppy.m3.goal_position = 0
    time.sleep(0.5)
    poppy.m4.goal_position = 0
    time.sleep(0.5)

def moveLeft():
    poppy.m4.goal_position = 30
    time.sleep(1)
def moveRight():
    poppy.m4.goal_position = -30
    time.sleep(1)
def moveUp():
    poppy.m3.goal_position = 30
    time.sleep(1)
def moveDown():
    poppy.m3.goal_position = -30
    time.sleep(1)

def main():
    # Calibrating robot before connecting to Ganglion board
    calibrateJoints()
    wakeUpJoints()
    startingPosition()

    # --- Board Setup ---
    BoardShim.enable_dev_board_logger()
    params = BrainFlowInputParams()
    
    # IMPORTANT: Change this to the COM port your Ganglion Dongle uses on Windows.
    params.serial_port = "/dev/ttyACM0"
    
    board_id = BoardIds.GANGLION_BOARD.value
    board = BoardShim(board_id, params)
    
    print("Connecting to Ganglion...")
    board.prepare_session()
    board.start_stream()
    
    print("Stream started! Waiting for buffer to fill...")
    time.sleep(2) # Give it 2 seconds to collect enough data for the filters
    
    emg_channels = BoardShim.get_emg_channels(board_id)
    
    try:
        print("--- LIVE MUSCLE STRENGTH ---")
        print("Flex your muscles to see the numbers spike!")
        
        while True:
            # Pull the last 256 samples from the board's ring buffer
            data = board.get_current_board_data(256)
            
            # Make sure we actually got a full chunk
            if data.shape[1] < 256:
                time.sleep(0.1)
                continue
            
            strengths = []
            
            # Process each of the 4 Ganglion channels
            for channel in emg_channels[:4]:
                raw_emg = data[channel]
                envelope = get_emg_envelope(raw_emg)
                
                # Take the average of the very last 10 samples of the envelope 
                # This gives us a highly stable, current "strength" metric
                current_strength = np.sqrt(np.mean(envelope[-50:]**2))
                strengths.append(current_strength)
            
            # Print the values formatted to 2 decimal places
            print(f"CH1: {strengths[0]:6.2f} | CH2: {strengths[1]:6.2f} | CH3: {strengths[2]:6.2f} | CH4: {strengths[3]:6.2f}")
            '''
            Threshold for movement is hardcoded at 100 for simlicity, but in a real application it would be best to calibrate this 
            threshold for each user. 
            '''
            if strengths[0] > 100:
                moveUp()
            elif strengths[1] > 100:
                moveDown()
            elif strengths[2] > 100:
                moveLeft()
            elif strengths[3] > 100:
                moveRight()
            else:
                resetPosition()

            # Loop roughly 5 times a second
            time.sleep(0.2) 
            
    except KeyboardInterrupt:
        print("\nStopping stream...")
    finally:
        '''Cleanup: Stop the stream, release the session, and put the robot to sleep'''
        sleepJoints()
        board.stop_stream()
        board.release_session()

if __name__ == "__main__":
    main()