import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from pydub import AudioSegment
import gc
import psutil
import time
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set matplotlib backend for better memory management
import matplotlib
matplotlib.use('Agg')

def get_audio_duration(audio_path):
    """Get audio duration in seconds"""
    try:
        y, sr = librosa.load(audio_path, sr=None, duration=1)
        duration = librosa.get_duration(path=audio_path)
        return duration, sr
    except Exception as e:
        print(f"Error getting audio duration: {e}")
        return None, None

def m4a_to_wav(m4a_path, wav_path, target_sr=22050):
    """Convert .m4a to .wav using pydub with high quality settings"""
    try:
        print("Converting M4A to WAV...")
        sound = AudioSegment.from_file(m4a_path, format="m4a")
        
        # Set high quality parameters
        sound = sound.set_frame_rate(target_sr)
        sound = sound.set_channels(1)  # Mono for better compression
        
        # Export with high quality settings
        sound.export(wav_path, format="wav", parameters=["-ac", "1", "-ar", str(target_sr)])
        print(f"✅ Converted to WAV: {wav_path}")
        return True
    except Exception as e:
        print(f"Error converting M4A to WAV: {e}")
        return False

def process_audio_in_chunks(audio_path, chunk_duration=300, sr=22050, n_fft=2048, hop_length=512, n_mels=128):
    """Process long audio files in chunks to avoid memory issues"""
    print(f"Processing audio in chunks of {chunk_duration} seconds...")
    
    # Get total duration
    total_duration, original_sr = get_audio_duration(audio_path)
    if total_duration is None:
        return None, None
    
    print(f"Total audio duration: {total_duration:.2f} seconds ({total_duration/3600:.2f} hours)")
    
    # Calculate number of chunks
    num_chunks = int(np.ceil(total_duration / chunk_duration))
    print(f"Processing {num_chunks} chunks...")
    
    # Initialize arrays to store results
    all_mel_specs = []
    chunk_times = []
    
    for i in tqdm(range(num_chunks), desc="Processing chunks"):
        start_time = i * chunk_duration
        end_time = min((i + 1) * chunk_duration, total_duration)
        
        try:
            # Load chunk
            y_chunk, sr = librosa.load(audio_path, sr=sr, offset=start_time, duration=chunk_duration)
            
            if len(y_chunk) == 0:
                continue
                
            # Create mel spectrogram for this chunk
            S_chunk = librosa.feature.melspectrogram(
                y=y_chunk,
                sr=sr,
                n_fft=n_fft,
                hop_length=hop_length,
                n_mels=n_mels,
                power=2.0,
                fmax=sr//2  # Use Nyquist frequency
            )
            
            # Convert to dB
            S_chunk_db = librosa.power_to_db(S_chunk, ref=np.max)
            
            all_mel_specs.append(S_chunk_db)
            chunk_times.append((start_time, end_time))
            
            # Memory cleanup
            del y_chunk, S_chunk, S_chunk_db
            gc.collect()
            
        except Exception as e:
            print(f"Error processing chunk {i}: {e}")
            continue
    
    if not all_mel_specs:
        print("No chunks were successfully processed!")
        return None, None
    
    # Concatenate all spectrograms
    print("Concatenating spectrograms...")
    full_mel_spec = np.concatenate(all_mel_specs, axis=1)
    
    # Clean up
    del all_mel_specs
    gc.collect()
    
    return full_mel_spec, sr

def audio_to_melspectrogram_enhanced(audio_path, png_out, npy_out, sr=22050, n_fft=2048, hop_length=512, n_mels=128):
    """Enhanced audio to mel-spectrogram conversion for long files"""
    print("Starting enhanced audio processing...")
    
    # Check available memory
    memory = psutil.virtual_memory()
    print(f"Available memory: {memory.available / (1024**3):.2f} GB")
    
    # Get audio duration
    duration, original_sr = get_audio_duration(audio_path)
    if duration is None:
        return False
    
    # Determine processing strategy based on duration
    if duration > 1800:  # More than 30 minutes
        print("Long audio detected, using chunked processing...")
        S_dB, sr = process_audio_in_chunks(audio_path, chunk_duration=600, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    else:
        print("Short audio, using direct processing...")
        try:
            y, sr = librosa.load(audio_path, sr=sr)
            S = librosa.feature.melspectrogram(
                y=y,
                sr=sr,
                n_fft=n_fft,
                hop_length=hop_length,
                n_mels=n_mels,
                power=2.0,
                fmax=sr//2
            )
            S_dB = librosa.power_to_db(S, ref=np.max)
        except Exception as e:
            print(f"Error in direct processing: {e}")
            return False
    
    if S_dB is None:
        print("Failed to generate spectrogram!")
        return False
    
    print(f"Spectrogram shape: {S_dB.shape}")
    print(f"Frequency bins: {S_dB.shape[0]}, Time frames: {S_dB.shape[1]}")
    
    # Save .npy (for reconstruction) with compression
    print("Saving NPY file...")
    try:
        np.savez_compressed(npy_out.replace('.npy', '.npz'), mel_spectrogram=S_dB, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
        print(f"✅ Saved compressed NPZ: {npy_out.replace('.npy', '.npz')}")
    except Exception as e:
        print(f"Error saving NPZ: {e}")
        # Fallback to regular npy
        np.save(npy_out, S_dB)
        print(f"✅ Saved NPY: {npy_out}")
    
    # Generate high-quality PNG
    print("Generating PNG visualization...")
    try:
        # Calculate appropriate figure size based on duration
        duration_hours = S_dB.shape[1] * hop_length / sr / 3600
        fig_width = max(20, min(100, duration_hours * 10))  # Scale with duration
        fig_height = 8
        
        plt.figure(figsize=(fig_width, fig_height), dpi=100)
        
        # Use a high-quality colormap
        librosa.display.specshow(
            S_dB, 
            sr=sr, 
            hop_length=hop_length,
            x_axis='time', 
            y_axis='mel', 
            cmap='magma',
            fmax=sr//2
        )
        
        plt.title(f'Mel Spectrogram - Duration: {duration_hours:.2f} hours', fontsize=14)
        plt.colorbar(format='%+2.0f dB')
        plt.tight_layout()
        
        # Save with high DPI for long files
        dpi = 150 if duration_hours > 2 else 300
        plt.savefig(png_out, bbox_inches='tight', pad_inches=0.1, dpi=dpi, facecolor='black')
        plt.close()
        
        print(f"✅ Saved PNG: {png_out}")
        
    except Exception as e:
        print(f"Error generating PNG: {e}")
        return False
    
    # Memory cleanup
    del S_dB
    gc.collect()
    
    return True


def validate_audio_file(audio_path):
    """Validate audio file before processing"""
    if not os.path.exists(audio_path):
        print(f"❌ Audio file not found: {audio_path}")
        return False
    
    try:
        duration, sr = get_audio_duration(audio_path)
        if duration is None:
            print("❌ Could not read audio file")
            return False
        
        print(f"✅ Audio file validated: {duration:.2f}s, {sr}Hz")
        return True
    except Exception as e:
        print(f"❌ Error validating audio file: {e}")
        return False

def create_output_directories():
    """Create output directories if they don't exist"""
    dirs = [
        "/Users/91.prince/Prince's folders/Audio-To-Image/Image-As-PNG",
        "/Users/91.prince/Prince's folders/Audio-To-Image/Image-As-NPY",
        "/Users/91.prince/Prince's folders/Audio-To-Image/Output-Audio-Wav"
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"✅ Directory ready: {dir_path}")

def get_optimal_parameters(duration_hours):
    """Get optimal parameters based on audio duration"""
    if duration_hours <= 1:
        return {
            'n_fft': 2048,
            'hop_length': 512,
            'n_mels': 128,
            'chunk_duration': 300
        }
    elif duration_hours <= 6:
        return {
            'n_fft': 4096,
            'hop_length': 1024,
            'n_mels': 256,
            'chunk_duration': 600
        }
    else:  # 6+ hours
        return {
            'n_fft': 8192,
            'hop_length': 2048,
            'n_mels': 512,
            'chunk_duration': 1200
        }

if __name__ == "__main__":
    print("🎵 Enhanced Audio-to-Image Converter")
    print("=" * 50)
    
    # Input audio file
    input_audio = "/Users/91.prince/Prince's folders/Audio-To-Image/Input-Audio/Sonepur 3.m4a"
    
    # Create output directories
    create_output_directories()
    
    # Validate input file
    if not validate_audio_file(input_audio):
        exit(1)
    
    # Get audio duration for parameter optimization
    duration, original_sr = get_audio_duration(input_audio)
    duration_hours = duration / 3600
    
    # Get optimal parameters
    params = get_optimal_parameters(duration_hours)
    print(f"📊 Audio duration: {duration_hours:.2f} hours")
    print(f"⚙️  Using parameters: n_fft={params['n_fft']}, hop_length={params['hop_length']}, n_mels={params['n_mels']}")
    
    # Output files
    base_name = os.path.splitext(os.path.basename(input_audio))[0]
    png_out = f"/Users/91.prince/Prince's folders/Audio-To-Image/Image-As-PNG/{base_name}_mel_enhanced.png"
    npy_out = f"/Users/91.prince/Prince's folders/Audio-To-Image/Image-As-NPY/{base_name}_mel_enhanced.npy"
    wav_tmp = f"/Users/91.prince/Prince's folders/Audio-To-Image/Output-Audio-Wav/{base_name}_temp.wav"
    
    start_time = time.time()
    
    try:
        # Step 1: Convert m4a → wav
        print("\n🔄 Step 1: Converting M4A to WAV...")
        if not m4a_to_wav(input_audio, wav_tmp, target_sr=22050):
            print("❌ Failed to convert M4A to WAV")
            exit(1)
        
        # Step 2: Convert wav → enhanced spectrogram
        print("\n🔄 Step 2: Generating enhanced mel-spectrogram...")
        success = audio_to_melspectrogram_enhanced(
            wav_tmp, 
            png_out, 
            npy_out,
            sr=22050,
            n_fft=params['n_fft'],
            hop_length=params['hop_length'],
            n_mels=params['n_mels']
        )
        
        if success:
            end_time = time.time()
            processing_time = end_time - start_time
            
            print("\n" + "=" * 50)
            print("✅ PROCESSING COMPLETED SUCCESSFULLY!")
            print(f"📁 PNG saved: {png_out}")
            print(f"📁 NPY saved: {npy_out}")
            print(f"⏱️  Processing time: {processing_time:.2f} seconds")
            print(f"📊 Audio duration: {duration_hours:.2f} hours")
            print("=" * 50)
        else:
            print("❌ Processing failed!")
            exit(1)
            
    except KeyboardInterrupt:
        print("\n⚠️  Processing interrupted by user")
        exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        exit(1)
    finally:
        # Clean up temporary WAV file
        if os.path.exists(wav_tmp):
            try:
                os.remove(wav_tmp)
                print(f"🧹 Cleaned up temporary file: {wav_tmp}")
            except:
                pass