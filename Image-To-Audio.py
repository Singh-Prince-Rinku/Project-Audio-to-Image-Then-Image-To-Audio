import numpy as np
import librosa
import soundfile as sf
import os
import time
import gc
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

def load_spectrogram_data(file_path):
    """Load spectrogram data from either NPY or NPZ format"""
    try:
        if file_path.endswith('.npz'):
            # Load compressed format with metadata
            data = np.load(file_path)
            mel_spec_db = data['mel_spectrogram']
            sr = int(data['sr'])
            n_fft = int(data['n_fft'])
            hop_length = int(data['hop_length'])
            n_mels = int(data['n_mels'])
            print(f"✅ Loaded NPZ: {mel_spec_db.shape}, sr={sr}, n_fft={n_fft}, hop_length={hop_length}, n_mels={n_mels}")
            return mel_spec_db, sr, n_fft, hop_length, n_mels
        else:
            # Load regular NPY format
            mel_spec_db = np.load(file_path)
            print(f"✅ Loaded NPY: {mel_spec_db.shape}")
            return mel_spec_db, 22050, 2048, 512, 128  # Default parameters
    except Exception as e:
        print(f"❌ Error loading spectrogram data: {e}")
        return None, None, None, None, None

def melspectrogram_to_audio_enhanced(file_path, output_wav, sr=None, n_fft=None, hop_length=None, n_mels=None):
    """Enhanced reconstruction from mel-spectrogram with better quality"""
    print("🎵 Starting enhanced audio reconstruction...")
    
    # Load spectrogram data
    mel_spec_db, loaded_sr, loaded_n_fft, loaded_hop_length, loaded_n_mels = load_spectrogram_data(file_path)
    
    if mel_spec_db is None:
        print("❌ Failed to load spectrogram data")
        return False
    
    # Use loaded parameters or defaults
    sr = sr or loaded_sr
    n_fft = n_fft or loaded_n_fft
    hop_length = hop_length or loaded_hop_length
    n_mels = n_mels or loaded_n_mels
    
    print(f"📊 Spectrogram shape: {mel_spec_db.shape}")
    print(f"⚙️  Parameters: sr={sr}, n_fft={n_fft}, hop_length={hop_length}, n_mels={n_mels}")
    
    # Calculate expected duration
    duration = mel_spec_db.shape[1] * hop_length / sr
    print(f"⏱️  Expected duration: {duration:.2f} seconds ({duration/3600:.2f} hours)")
    
    try:
        # Convert dB → power
        print("🔄 Converting dB to power...")
        mel_spec = librosa.db_to_power(mel_spec_db)
        
        # Memory cleanup
        del mel_spec_db
        gc.collect()
        
        # Enhanced reconstruction with better parameters
        print("🔄 Reconstructing audio waveform...")
        
        # Use Griffin-Lim algorithm with more iterations for better quality
        n_iter = 128 if duration > 3600 else 64  # More iterations for long audio
        
        audio = librosa.feature.inverse.mel_to_audio(
            mel_spec,
            sr=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_iter=n_iter,
            fmax=sr//2  # Use Nyquist frequency
        )
        
        # Memory cleanup
        del mel_spec
        gc.collect()
        
        # Normalize audio to prevent clipping
        print("🔄 Normalizing audio...")
        audio = librosa.util.normalize(audio)
        
        # Save audio with high quality settings
        print("💾 Saving reconstructed audio...")
        sf.write(
            output_wav, 
            audio, 
            sr, 
            subtype='PCM_24',  # High quality 24-bit
            format='WAV'
        )
        
        # Verify the saved file
        if os.path.exists(output_wav):
            file_size = os.path.getsize(output_wav) / (1024 * 1024)  # MB
            print(f"✅ Reconstructed audio saved: {output_wav}")
            print(f"📁 File size: {file_size:.2f} MB")
            print(f"⏱️  Duration: {len(audio)/sr:.2f} seconds")
            return True
        else:
            print("❌ Failed to save audio file")
            return False
            
    except Exception as e:
        print(f"❌ Error during reconstruction: {e}")
        return False

def validate_reconstruction(input_file, output_file):
    """Validate the reconstruction quality"""
    try:
        # Load original and reconstructed audio
        orig_audio, orig_sr = librosa.load(input_file, sr=None)
        recon_audio, recon_sr = librosa.load(output_file, sr=orig_sr)
        
        # Basic validation
        duration_diff = abs(len(orig_audio) - len(recon_audio)) / orig_sr
        print(f"📊 Duration difference: {duration_diff:.3f} seconds")
        
        if duration_diff < 1.0:  # Less than 1 second difference
            print("✅ Duration validation passed")
        else:
            print("⚠️  Duration validation warning")
            
        return True
        
    except Exception as e:
        print(f"⚠️  Could not validate reconstruction: {e}")
        return False

def create_output_directory():
    """Create output directory if it doesn't exist"""
    output_dir = "/Users/91.prince/Prince's folders/Audio-To-Image/Output-Audio-Wav"
    os.makedirs(output_dir, exist_ok=True)
    print(f"✅ Output directory ready: {output_dir}")

if __name__ == "__main__":
    print("🎵 Enhanced Image-to-Audio Converter")
    print("=" * 50)
    
    # Create output directory
    create_output_directory()
    
    # Try to find the most recent spectrogram file
    npy_dir = "/Users/91.prince/Prince's folders/Audio-To-Image/Image-As-NPY"
    
    # Look for NPZ files first (enhanced format)
    npz_files = [f for f in os.listdir(npy_dir) if f.endswith('.npz')]
    npy_files = [f for f in os.listdir(npy_dir) if f.endswith('.npy')]
    
    if npz_files:
        input_file = os.path.join(npy_dir, npz_files[0])
        print(f"📁 Using enhanced NPZ file: {input_file}")
    elif npy_files:
        input_file = os.path.join(npy_dir, npy_files[0])
        print(f"📁 Using NPY file: {input_file}")
    else:
        print("❌ No spectrogram files found in the directory")
        exit(1)
    
    # Generate output filename
    base_name = os.path.splitext(os.path.basename(input_file))[0]
    output_wav = f"/Users/91.prince/Prince's folders/Audio-To-Image/Output-Audio-Wav/{base_name}_reconstructed_enhanced.wav"
    
    start_time = time.time()
    
    try:
        # Reconstruct audio
        success = melspectrogram_to_audio_enhanced(input_file, output_wav)
        
        if success:
            end_time = time.time()
            processing_time = end_time - start_time
            
            print("\n" + "=" * 50)
            print("✅ RECONSTRUCTION COMPLETED SUCCESSFULLY!")
            print(f"📁 Audio saved: {output_wav}")
            print(f"⏱️  Processing time: {processing_time:.2f} seconds")
            print("=" * 50)
            
            # Optional validation (if original audio exists)
            original_audio = "/Users/91.prince/Prince's folders/Audio-To-Image/Sonepur 3.m4a"
            if os.path.exists(original_audio):
                print("\n🔍 Validating reconstruction quality...")
                validate_reconstruction(original_audio, output_wav)
        else:
            print("❌ Reconstruction failed!")
            exit(1)
            
    except KeyboardInterrupt:
        print("\n⚠️  Reconstruction interrupted by user")
        exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        exit(1)