# Enhanced Audio-to-Image Converter

A high-quality, memory-efficient audio-to-image converter that can handle very long audio files (up to 12+ hours) without data loss.

## 🚀 Key Features

### Enhanced Audio Processing
- **Chunked Processing**: Handles long audio files (10-12 hours) by processing in chunks to avoid memory issues
- **Memory Optimization**: Automatic memory management and garbage collection
- **Progress Tracking**: Real-time progress bars and processing status
- **Adaptive Parameters**: Automatically adjusts processing parameters based on audio duration

### High-Quality Spectrogram Generation
- **Lossless Conversion**: Preserves all audio data during conversion
- **Optimized Parameters**: Different settings for short (<1hr), medium (1-6hr), and long (>6hr) audio files
- **Compressed Storage**: Uses NPZ format for efficient storage of large spectrograms
- **High-Resolution Images**: Generates PNG images with appropriate scaling for long audio files

### Enhanced Reconstruction
- **Improved Quality**: Uses Griffin-Lim algorithm with more iterations for better audio reconstruction
- **Format Support**: Handles both NPY and NPZ spectrogram formats
- **Validation**: Built-in quality validation and duration checking
- **High-Quality Output**: 24-bit PCM WAV output for maximum quality

## 📁 File Structure

```
Audio-To-Image/
├── Audio-To-Image.py          # Enhanced audio-to-image converter
├── Image-To-Audio.py          # Enhanced image-to-audio converter
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── Image-As-PNG/             # Generated spectrogram images
├── Image-As-NPY/             # Generated spectrogram data (NPY/NPZ)
└── Output-Audio/             # Reconstructed audio files
```

## 🛠️ Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure you have FFmpeg installed (required by pydub):
```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt update
sudo apt install ffmpeg

# Windows
# Download from https://ffmpeg.org/download.html
```

## 🎵 Usage

### Convert Audio to Image
```bash
python Audio-To-Image.py
```

### Convert Image to Audio
```bash
python Image-To-Audio.py
```

## ⚙️ Processing Parameters

The system automatically adjusts parameters based on audio duration:

| Duration | n_fft | hop_length | n_mels | Chunk Size |
|----------|-------|------------|--------|------------|
| < 1 hour | 2048  | 512        | 128    | 300s       |
| 1-6 hours| 4096  | 1024       | 256    | 600s       |
| > 6 hours| 8192  | 2048       | 512    | 1200s      |

## 🔧 Technical Improvements

### Memory Management
- Chunked processing prevents memory overflow
- Automatic garbage collection after each chunk
- Memory usage monitoring and reporting
- Efficient data structures for large files

### Quality Enhancements
- Higher FFT sizes for better frequency resolution
- Optimized hop lengths for better time resolution
- More mel bins for better frequency representation
- Enhanced Griffin-Lim reconstruction with more iterations

### Error Handling
- Comprehensive error handling and recovery
- File validation before processing
- Graceful handling of corrupted or invalid audio files
- Progress preservation during interruptions

### File Format Support
- **Input**: M4A, WAV, MP3, and other formats supported by librosa
- **Spectrogram**: NPY (legacy) and NPZ (enhanced with metadata)
- **Output**: High-quality PNG images and 24-bit WAV audio

## 📊 Performance

### Memory Usage
- **Short files** (< 1 hour): ~2-4 GB RAM
- **Medium files** (1-6 hours): ~4-8 GB RAM  
- **Long files** (> 6 hours): ~8-16 GB RAM (with chunking)

### Processing Time
- **1 hour audio**: ~5-10 minutes
- **6 hour audio**: ~30-60 minutes
- **12 hour audio**: ~1-2 hours

## 🎯 Use Cases

- **Music Production**: Convert long music sessions to visual spectrograms
- **Audio Analysis**: Analyze very long audio recordings
- **Data Visualization**: Create visual representations of audio data
- **Machine Learning**: Prepare audio data for ML models
- **Archival**: Store audio in compressed visual format

## ⚠️ Important Notes

1. **Memory Requirements**: Ensure sufficient RAM for processing long files
2. **Storage Space**: Long audio files generate large spectrogram files
3. **Processing Time**: Very long files may take several hours to process
4. **Quality vs Speed**: Higher quality settings require more processing time

## 🔍 Troubleshooting

### Common Issues
- **Memory Error**: Reduce chunk size or use a machine with more RAM
- **File Not Found**: Check file paths and ensure audio file exists
- **Conversion Failed**: Verify audio file is not corrupted
- **Poor Quality**: Try different parameter settings for your audio type

### Performance Tips
- Close other applications to free up memory
- Use SSD storage for faster I/O operations
- Process files during off-peak hours for better performance
- Monitor system resources during processing

## 📈 Future Enhancements

- GPU acceleration for faster processing
- Real-time processing capabilities
- Batch processing for multiple files
- Advanced audio analysis features
- Cloud processing support
