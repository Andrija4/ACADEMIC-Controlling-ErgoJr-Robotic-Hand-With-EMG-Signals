import time
import numpy as np
from scipy.signal import butter, lfilter, iirnotch
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
from pypot.creatures import PoppyErgoJr

# --- DSP Constants ---
FS = 200.0  
NYQ = 0.5 * FS 

poppy = PoppyErgoJr(camera = 'dummy')

def get_emg_envelope(raw_data_chunk):
    """Processes a chunk of raw EMG data and returns the smoothed linear envelope."""
    # 1. 50 Hz Notch Filter 
    b_notch, a_notch = iirnotch(50.0 / NYQ, 30.0)
    notched = lfilter(b_notch, a_notch, raw_data_chunk)
    
    # 2. Bandpass Filter (15 Hz - 80 Hz)
    b_band, a_band = butter(4, [15.0 / NYQ, 80.0 / NYQ], btype='band')
    bandpassed = lfilter(b_band, a_band, notched)
    
    # 3. Rectification
    rectified = np.abs(bandpassed)
    
    # 4. Low-pass Filter (2 Hz cutoff)
    b_low, a_low = butter(4, 2.0 / NYQ, btype='low')
    smoothed_envelope = lfilter(b_low, a_low, rectified)
    
    return smoothed_envelope

def calibrateJoints():
    poppy.m1.moving_speed = 80
    poppy.m2.moving_speed = 80
    poppy.m3.moving_speed = 80
    poppy.m4.moving_speed = 80
    poppy.m5.moving_speed = 80
    poppy.m6.moving_speed = 80

def sleepJoints():
    poppy.m1.compliant = True
    poppy.m2.compliant = True
    poppy.m3.compliant = True
    poppy.m4.compliant = True
    poppy.m5.compliant = True
    poppy.m6.compliant = True
    time.sleep(1)

def wakeUpJoints():
    poppy.m1.compliant = False
    poppy.m2.compliant = False
    poppy.m3.compliant = False
    poppy.m4.compliant = False
    poppy.m5.compliant = False
    poppy.m6.compliant = False
    time.sleep(1)

def startingPosition():
    poppy.m1.goal_position = 0
    time.sleep(0.5)
    poppy.m2.goal_position = 0
    time.sleep(0.5)
    poppy.m3.goal_position = 0
    time.sleep(0.5)
    poppy.m4.goal_position = 0
    time.sleep(0.5)
    poppy.m5.goal_position = 0
    time.sleep(0.5)
    poppy.m6.goal_position = 0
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
                current_strength = np.mean(envelope[-10:])
                strengths.append(current_strength)
            
            # Print the values formatted to 2 decimal places
            print(f"CH1: {strengths[0]:6.2f} | CH2: {strengths[1]:6.2f} | CH3: {strengths[2]:6.2f} | CH4: {strengths[3]:6.2f}")
            
            if strengths[0] > 100:
                moveUp()
            else:
                poppy.m3.goal_position = 0
            if strengths[1] > 100:
                moveDown()
            else:
                poppy.m3.goal_position = 0
            if strengths[2] > 100:
                moveLeft()
            else:
                poppy.m4.goal_position = 0
            if strengths[3] > 100:
                moveRight()
            else:
                poppy.m4.goal_position = 0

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