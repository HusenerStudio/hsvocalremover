// Global variables
let audioContext;
let audioBuffer;
let audioSource;
let isPlaying = false;
let currentTime = 0;
let duration = 0;
let animationId;
let selectedFile = null;

// Online model settings
const onlineSettings = {
    provider: 'replicate',
    replicateToken: '',
    modelName: 'htdemucs',
    stem: 'no_stem'
};

// DOM elements
const uploadArea = document.getElementById('uploadArea');
const audioFile = document.getElementById('audioFile');
const audioPlayerSection = document.getElementById('audioPlayerSection');
const processingSection = document.getElementById('processingSection');
const progressSection = document.getElementById('progressSection');
const resultSection = document.getElementById('resultSection');
const fileName = document.getElementById('fileName');
const playBtn = document.getElementById('playBtn');
const progressBar = document.getElementById('progressBar');
const currentTimeDisplay = document.getElementById('currentTime');
const durationDisplay = document.getElementById('duration');
const volumeSlider = document.getElementById('volumeSlider');
const waveform = document.getElementById('waveform');
const intensitySlider = document.getElementById('intensity');
const intensityValue = document.getElementById('intensityValue');
const processBtn = document.getElementById('processBtn');
const previewBtn = document.getElementById('previewBtn');
const changeFileBtn = document.getElementById('changeFile');
const progressBarFill = document.getElementById('progressBarFill');
const progressText = document.getElementById('progressText');
const downloadBtn = document.getElementById('downloadBtn');
const processAnotherBtn = document.getElementById('processAnotherBtn');
const resultAudio = document.getElementById('resultAudio');
const settingsBtn = document.getElementById('settingsBtn');
const settingsModal = document.getElementById('settingsModal');
const closeSettings = document.getElementById('closeSettings');
const saveSettings = document.getElementById('saveSettings');
const providerSelect = document.getElementById('providerSelect');
const replicateTokenInput = document.getElementById('replicateToken');
const replicateModelNameSelect = document.getElementById('replicateModelName');
const replicateStemSelect = document.getElementById('replicateStem');

// Initialize the application
document.addEventListener('DOMContentLoaded', function() {
    initializeAudioContext();
    setupEventListeners();
    updateIntensityDisplay();
});

// Initialize Web Audio API
function initializeAudioContext() {
    try {
        audioContext = new (window.AudioContext || window.webkitAudioContext)();
    } catch (error) {
        console.error('Web Audio API not supported:', error);
        showNotification('Your browser does not support Web Audio API', 'error');
    }
}

// Setup all event listeners
function setupEventListeners() {
    // File upload events
    uploadArea.addEventListener('click', () => audioFile.click());
    uploadArea.addEventListener('dragover', handleDragOver);
    uploadArea.addEventListener('dragleave', handleDragLeave);
    uploadArea.addEventListener('drop', handleDrop);
    audioFile.addEventListener('change', handleFileSelect);

    // Audio player controls
    playBtn.addEventListener('click', togglePlayPause);
    progressBar.addEventListener('input', seekAudio);
    volumeSlider.addEventListener('input', adjustVolume);

    // Processing controls
    intensitySlider.addEventListener('input', updateIntensityDisplay);
    processBtn.addEventListener('click', processAudio);
    previewBtn.addEventListener('click', previewProcessing);
    changeFileBtn.addEventListener('click', changeFile);

    // Result actions
    downloadBtn.addEventListener('click', downloadResult);
    processAnotherBtn.addEventListener('click', processAnother);

    // Settings
    loadSettingsFromStorage();
    settingsBtn.addEventListener('click', () => {
        openSettingsModal();
    });
    closeSettings.addEventListener('click', () => {
        closeSettingsModal();
    });
    saveSettings.addEventListener('click', () => {
        saveSettingsToStorage();
        closeSettingsModal();
        showNotification('Settings saved', 'success');
    });
}

// File drag and drop handlers
function handleDragOver(e) {
    e.preventDefault();
    uploadArea.classList.add('dragover');
}

function handleDragLeave(e) {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
}

function handleDrop(e) {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
}

function handleFileSelect(e) {
    const file = e.target.files[0];
    if (file) {
        handleFile(file);
    }
}

// Handle file processing
async function handleFile(file) {
    if (!isAudioFile(file)) {
        showNotification('Please select a valid audio file', 'error');
        return;
    }

    try {
        showNotification('Loading audio file...', 'info');
        
        selectedFile = file;
        const arrayBuffer = await file.arrayBuffer();
        audioBuffer = await audioContext.decodeAudioData(arrayBuffer);
        
        fileName.textContent = file.name;
        duration = audioBuffer.duration;
        
        updateTimeDisplay();
        drawWaveform();
        showAudioPlayer();
        showProcessingOptions();
        
        showNotification('Audio file loaded successfully!', 'success');
    } catch (error) {
        console.error('Error loading audio file:', error);
        showNotification('Error loading audio file. Please try a different format.', 'error');
    }
}

function isAudioFile(file) {
    const audioTypes = ['audio/mp3', 'audio/wav', 'audio/flac', 'audio/m4a', 'audio/mpeg', 'audio/ogg'];
    return audioTypes.includes(file.type) || file.name.match(/\.(mp3|wav|flac|m4a|ogg)$/i);
}

// Audio player functions
function togglePlayPause() {
    if (isPlaying) {
        pauseAudio();
    } else {
        playAudio();
    }
}

function playAudio() {
    if (!audioBuffer) return;

    if (audioSource) {
        audioSource.stop();
    }

    audioSource = audioContext.createBufferSource();
    audioSource.buffer = audioBuffer;
    
    const gainNode = audioContext.createGain();
    gainNode.gain.value = volumeSlider.value / 100;
    
    audioSource.connect(gainNode);
    gainNode.connect(audioContext.destination);
    
    audioSource.start(0, currentTime);
    isPlaying = true;
    playBtn.innerHTML = '<i class="fas fa-pause"></i>';
    
    startTimeUpdate();
    
    audioSource.onended = () => {
        if (currentTime >= duration) {
            currentTime = 0;
            progressBar.value = 0;
        }
        pauseAudio();
    };
}

function pauseAudio() {
    if (audioSource) {
        audioSource.stop();
        audioSource = null;
    }
    isPlaying = false;
    playBtn.innerHTML = '<i class="fas fa-play"></i>';
    stopTimeUpdate();
}

function seekAudio() {
    currentTime = (progressBar.value / 100) * duration;
    if (isPlaying) {
        pauseAudio();
        playAudio();
    }
    updateTimeDisplay();
}

function adjustVolume() {
    if (audioSource) {
        // Volume will be applied on next play
    }
}

function startTimeUpdate() {
    const startTime = audioContext.currentTime - currentTime;
    
    function updateTime() {
        if (isPlaying) {
            currentTime = audioContext.currentTime - startTime;
            if (currentTime >= duration) {
                currentTime = duration;
                pauseAudio();
                return;
            }
            
            progressBar.value = (currentTime / duration) * 100;
            updateTimeDisplay();
            animationId = requestAnimationFrame(updateTime);
        }
    }
    
    updateTime();
}

function stopTimeUpdate() {
    if (animationId) {
        cancelAnimationFrame(animationId);
    }
}

function updateTimeDisplay() {
    currentTimeDisplay.textContent = formatTime(currentTime);
    durationDisplay.textContent = formatTime(duration);
}

function formatTime(seconds) {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, '0')}`;
}

// Waveform visualization
function drawWaveform() {
    const canvas = waveform;
    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;
    
    ctx.clearRect(0, 0, width, height);
    
    if (!audioBuffer) return;
    
    const data = audioBuffer.getChannelData(0);
    const step = Math.ceil(data.length / width);
    const amp = height / 2;
    
    ctx.fillStyle = '#667eea';
    ctx.globalAlpha = 0.6;
    
    for (let i = 0; i < width; i++) {
        let min = 1.0;
        let max = -1.0;
        
        for (let j = 0; j < step; j++) {
            const datum = data[(i * step) + j];
            if (datum < min) min = datum;
            if (datum > max) max = datum;
        }
        
        ctx.fillRect(i, (1 + min) * amp, 1, Math.max(1, (max - min) * amp));
    }
    
    ctx.globalAlpha = 1.0;
}

// Processing functions
function updateIntensityDisplay() {
    intensityValue.textContent = intensitySlider.value;
}

async function processAudio() {
    if (!audioBuffer) {
        showNotification('Please select an audio file first', 'error');
        return;
    }

    // Validate audio buffer
    if (!audioBuffer.length || audioBuffer.length === 0) {
        showNotification('Invalid audio file. Please select a different file.', 'error');
        return;
    }

    showProgressSection();
    hideProcessingOptions();
    
    try {
        const method = document.getElementById('removalMethod').value;
        progressText.textContent = 'Starting vocal removal process...';
        progressBarFill.style.width = '5%';

        if (method === 'online') {
            const instrumentalUrl = await processWithOnlineModel();
            // For online model, stream from URL and prepare download
            hideProgressSection();
            resultSection.style.display = 'block';
            resultSection.classList.add('fade-in');
            // Use default audio element for streaming URL
            resultAudio.style.display = 'block';
            resultAudio.src = instrumentalUrl;
            resultAudio.load();
            // Fetch the file and create a blob URL for download
            const resp = await fetch(instrumentalUrl);
            const blob = await resp.blob();
            if (window.processedAudioUrl) URL.revokeObjectURL(window.processedAudioUrl);
            window.processedAudioBlob = blob;
            window.processedAudioUrl = URL.createObjectURL(blob);
            showNotification('Online separation complete! Preview and download are ready.', 'success');
        } else {
            const processedBuffer = await performVocalRemoval();
            
            if (!processedBuffer || processedBuffer.length === 0) {
                throw new Error('Processing resulted in empty audio buffer');
            }
            
            showResult(processedBuffer);
            showNotification('Vocal removal completed successfully! You can now play and download your instrumental track.', 'success');
        }
    } catch (error) {
        console.error('Processing error:', error);
        let errorMessage = 'Error processing audio. ';
        
        if (error.message.includes('Stereo audio required')) {
            errorMessage += 'This method requires a stereo audio file. Please try a different removal method or use a stereo audio file.';
        } else if (error.message.includes('Missing Replicate API token')) {
            errorMessage += 'Please open Settings and paste your Replicate API token.';
        } else if (error.message.includes('Online model')) {
            errorMessage += 'The online model failed. Please try again later or switch to a local method.';
        } else if (error.message.includes('Failed to convert')) {
            errorMessage += 'Failed to create output file. Please try again.';
        } else {
            errorMessage += 'Please try again or use a different removal method.';
        }
        
        showNotification(errorMessage, 'error');
        showProcessingOptions();
        hideProgressSection();
    }
}

// Online model integration (Replicate Demucs)
async function processWithOnlineModel() {
    if (!selectedFile) {
        throw new Error('Online model requires the original audio file');
    }
    // Load settings
    const token = onlineSettings.replicateToken;
    if (!token) {
        throw new Error('Missing Replicate API token');
    }

    progressText.textContent = 'Uploading audio to online model...';
    progressBarFill.style.width = '15%';

    // Upload file to Replicate to get a URL
    const uploadUrl = 'https://api.replicate.com/v1/files';
    const formData = new FormData();
    formData.append('file', selectedFile);
    const uploadResp = await fetch(uploadUrl, {
        method: 'POST',
        headers: {
            Authorization: `Token ${token}`
        },
        body: formData
    });
    if (!uploadResp.ok) {
        throw new Error('Online model upload failed');
    }
    const uploadJson = await uploadResp.json();
    const fileUrl = uploadJson.urls?.get || uploadJson.url || uploadJson.file?.url || uploadJson?.serve_url || uploadJson?.id; // attempt common fields
    if (!fileUrl) {
        throw new Error('Online model upload returned no URL');
    }

    progressText.textContent = 'Starting online separation (Demucs)...';
    progressBarFill.style.width = '35%';

    // Start prediction using model endpoint without version
    const predictUrl = 'https://api.replicate.com/v1/models/cjwbw/demucs/predictions';
    const input = {
        audio: fileUrl,
        model_name: onlineSettings.modelName || 'htdemucs',
        stem: onlineSettings.stem || 'no_stem',
        output_format: 'mp3'
    };
    const predictResp = await fetch(predictUrl, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
            Authorization: `Token ${token}`
        },
        body: JSON.stringify({ input })
    });
    if (!predictResp.ok) {
        throw new Error('Online model prediction start failed');
    }
    const predictJson = await predictResp.json();
    const predictionId = predictJson.id;
    if (!predictionId) {
        throw new Error('Online model prediction did not return an id');
    }

    // Poll prediction status
    progressText.textContent = 'Processing online...';
    progressBarFill.style.width = '50%';
    let status = predictJson.status;
    let output;
    const statusUrl = `https://api.replicate.com/v1/predictions/${predictionId}`;
    while (status && status !== 'succeeded' && status !== 'failed' && status !== 'cancelled') {
        await new Promise(r => setTimeout(r, 2000));
        const statusResp = await fetch(statusUrl, {
            headers: { Authorization: `Token ${token}` }
        });
        const statusJson = await statusResp.json();
        status = statusJson.status;
        output = statusJson.output;
        const pct = status === 'starting' ? 60 : status === 'processing' ? 80 : 90;
        progressBarFill.style.width = `${pct}%`;
        progressText.textContent = `Online status: ${status}`;
    }
    if (status !== 'succeeded') {
        throw new Error('Online model failed');
    }

    // The model outputs multiple stems; choose instrumental (other)
    // Common keys: vocals, other, drums, bass.
    let instrumentalUrl = null;
    if (output) {
        if (typeof output === 'object' && !Array.isArray(output)) {
            instrumentalUrl = output.other || output.instrumental || output.music || null;
        } else if (Array.isArray(output)) {
            // Some versions return array of URLs; try to pick non-vocals
            instrumentalUrl = output.find(u => typeof u === 'string' && u.toLowerCase().includes('other')) || output[0];
        }
    }
    if (!instrumentalUrl) {
        throw new Error('Online model returned no instrumental output');
    }
    progressBarFill.style.width = '100%';
    progressText.textContent = 'Online separation complete';

    return instrumentalUrl;
}

function openSettingsModal() {
    providerSelect.value = onlineSettings.provider;
    replicateTokenInput.value = onlineSettings.replicateToken;
    replicateModelNameSelect.value = onlineSettings.modelName;
    replicateStemSelect.value = onlineSettings.stem;
    settingsModal.style.display = 'flex';
}

function closeSettingsModal() {
    settingsModal.style.display = 'none';
}

function saveSettingsToStorage() {
    onlineSettings.provider = providerSelect.value;
    onlineSettings.replicateToken = replicateTokenInput.value.trim();
    onlineSettings.modelName = replicateModelNameSelect.value;
    onlineSettings.stem = replicateStemSelect.value;
    try {
        localStorage.setItem('hsvr_online_settings', JSON.stringify(onlineSettings));
    } catch (e) {
        console.warn('Unable to persist settings', e);
    }
}

function loadSettingsFromStorage() {
    try {
        const raw = localStorage.getItem('hsvr_online_settings');
        if (raw) {
            const saved = JSON.parse(raw);
            Object.assign(onlineSettings, saved);
        }
    } catch (e) {
        // ignore
    }
}

async function previewProcessing() {
    if (!audioBuffer) {
        showNotification('Please select an audio file first', 'error');
        return;
    }
    
    showNotification('Generating preview...', 'info');
    
    try {
        // Create a short preview (first 10 seconds)
        const previewDuration = Math.min(10, audioBuffer.duration);
        const previewBuffer = audioContext.createBuffer(
            audioBuffer.numberOfChannels,
            previewDuration * audioBuffer.sampleRate,
            audioBuffer.sampleRate
        );
        
        // Copy first 10 seconds
        for (let channel = 0; channel < audioBuffer.numberOfChannels; channel++) {
            const originalData = audioBuffer.getChannelData(channel);
            const previewData = previewBuffer.getChannelData(channel);
            for (let i = 0; i < previewData.length; i++) {
                previewData[i] = originalData[i];
            }
        }
        
        const processedPreview = await performVocalRemoval(previewBuffer);
        
        // Play preview
        if (audioSource) {
            audioSource.stop();
        }
        
        audioSource = audioContext.createBufferSource();
        audioSource.buffer = processedPreview;
        
        const gainNode = audioContext.createGain();
        gainNode.gain.value = volumeSlider.value / 100;
        
        audioSource.connect(gainNode);
        gainNode.connect(audioContext.destination);
        audioSource.start(0);
        
        showNotification('Preview playing! This is how your processed audio will sound.', 'success');
    } catch (error) {
        console.error('Preview error:', error);
        showNotification('Error generating preview. Please try again.', 'error');
    }
}

async function performVocalRemoval(inputBuffer = audioBuffer) {
    const method = document.getElementById('removalMethod').value;
    const intensity = parseInt(intensitySlider.value);
    const preserveBass = document.getElementById('preserveBass').checked;
    
    progressText.textContent = 'Analyzing audio structure...';
    progressBarFill.style.width = '10%';
    await new Promise(resolve => setTimeout(resolve, 200));
    
    let processedBuffer;
    
    switch (method) {
        case 'center':
            processedBuffer = await centerChannelRemoval(inputBuffer, intensity, preserveBass);
            break;
        case 'karaoke':
            processedBuffer = await karaokeFilter(inputBuffer, intensity, preserveBass);
            break;
        case 'ai':
            processedBuffer = await frequencyBasedRemoval(inputBuffer, intensity, preserveBass);
            break;
        default:
            processedBuffer = await centerChannelRemoval(inputBuffer, intensity, preserveBass);
    }
    
    progressText.textContent = 'Finalizing output...';
    progressBarFill.style.width = '100%';
    await new Promise(resolve => setTimeout(resolve, 200));
    
    return processedBuffer;
}

async function centerChannelRemoval(buffer, intensity, preserveBass) {
    progressText.textContent = 'Applying center channel extraction...';
    progressBarFill.style.width = '30%';
    await new Promise(resolve => setTimeout(resolve, 200));
    
    if (buffer.numberOfChannels < 2) {
        throw new Error('Stereo audio required for center channel removal');
    }
    
    const processedBuffer = audioContext.createBuffer(
        2, // Keep stereo output
        buffer.length,
        buffer.sampleRate
    );
    
    const leftChannel = buffer.getChannelData(0);
    const rightChannel = buffer.getChannelData(1);
    const processedLeft = processedBuffer.getChannelData(0);
    const processedRight = processedBuffer.getChannelData(1);
    
    const intensityFactor = intensity / 10;
    
    progressText.textContent = 'Processing stereo channels...';
    progressBarFill.style.width = '60%';
    await new Promise(resolve => setTimeout(resolve, 200));
    
    for (let i = 0; i < buffer.length; i++) {
        // Center channel extraction: subtract common information
        const centerSignal = (leftChannel[i] + rightChannel[i]) / 2;
        
        // Apply intensity factor
        const removedLeft = leftChannel[i] - (centerSignal * intensityFactor);
        const removedRight = rightChannel[i] - (centerSignal * intensityFactor);
        
        // Preserve bass frequencies if enabled
        if (preserveBass && i > 0) {
            const bassFreqThreshold = 0.1; // Low frequency preservation
            const leftBass = leftChannel[i] * bassFreqThreshold;
            const rightBass = rightChannel[i] * bassFreqThreshold;
            
            processedLeft[i] = removedLeft + leftBass;
            processedRight[i] = removedRight + rightBass;
        } else {
            processedLeft[i] = removedLeft;
            processedRight[i] = removedRight;
        }
        
        // Normalize to prevent clipping
        processedLeft[i] = Math.max(-1, Math.min(1, processedLeft[i]));
        processedRight[i] = Math.max(-1, Math.min(1, processedRight[i]));
    }
    
    progressText.textContent = 'Optimizing audio quality...';
    progressBarFill.style.width = '80%';
    await new Promise(resolve => setTimeout(resolve, 200));
    
    return processedBuffer;
}

async function karaokeFilter(buffer, intensity, preserveBass) {
    progressText.textContent = 'Applying karaoke filter...';
    progressBarFill.style.width = '30%';
    await new Promise(resolve => setTimeout(resolve, 200));
    
    if (buffer.numberOfChannels < 2) {
        throw new Error('Stereo audio required for karaoke filter');
    }
    
    const processedBuffer = audioContext.createBuffer(
        2,
        buffer.length,
        buffer.sampleRate
    );
    
    const leftChannel = buffer.getChannelData(0);
    const rightChannel = buffer.getChannelData(1);
    const processedLeft = processedBuffer.getChannelData(0);
    const processedRight = processedBuffer.getChannelData(1);
    
    const intensityFactor = intensity / 10;
    
    progressText.textContent = 'Isolating vocal frequencies...';
    progressBarFill.style.width = '60%';
    await new Promise(resolve => setTimeout(resolve, 200));
    
    for (let i = 0; i < buffer.length; i++) {
        // Karaoke effect: invert one channel and mix
        const difference = (leftChannel[i] - rightChannel[i]) * intensityFactor;
        
        if (preserveBass) {
            // Preserve low frequencies
            const bassPreservation = 0.3;
            const leftBass = leftChannel[i] * bassPreservation;
            const rightBass = rightChannel[i] * bassPreservation;
            
            processedLeft[i] = difference + leftBass;
            processedRight[i] = -difference + rightBass;
        } else {
            processedLeft[i] = difference;
            processedRight[i] = -difference;
        }
        
        // Normalize
        processedLeft[i] = Math.max(-1, Math.min(1, processedLeft[i]));
        processedRight[i] = Math.max(-1, Math.min(1, processedRight[i]));
    }
    
    progressText.textContent = 'Optimizing audio quality...';
    progressBarFill.style.width = '80%';
    await new Promise(resolve => setTimeout(resolve, 200));
    
    return processedBuffer;
}

async function frequencyBasedRemoval(buffer, intensity, preserveBass) {
    progressText.textContent = 'Analyzing frequency spectrum...';
    progressBarFill.style.width = '20%';
    await new Promise(resolve => setTimeout(resolve, 200));
    
    const processedBuffer = audioContext.createBuffer(
        buffer.numberOfChannels,
        buffer.length,
        buffer.sampleRate
    );
    
    progressText.textContent = 'Applying frequency-based vocal removal...';
    progressBarFill.style.width = '40%';
    await new Promise(resolve => setTimeout(resolve, 200));
    
    // Process each channel
    for (let channel = 0; channel < buffer.numberOfChannels; channel++) {
        const inputData = buffer.getChannelData(channel);
        const outputData = processedBuffer.getChannelData(channel);
        
        // Apply high-pass and low-pass filters to remove vocal frequency range
        const vocalFreqStart = 0.1; // Approximate vocal frequency range
        const vocalFreqEnd = 0.8;
        const intensityFactor = intensity / 10;
        
        for (let i = 0; i < inputData.length; i++) {
            let sample = inputData[i];
            
            // Simple frequency-based attenuation
            // This is a simplified approach - real implementation would use FFT
            if (i > 1 && i < inputData.length - 1) {
                // High frequency content (likely vocals)
                const highFreq = Math.abs(inputData[i] - inputData[i-1]);
                
                if (highFreq > vocalFreqStart && highFreq < vocalFreqEnd) {
                    // Attenuate vocal frequencies
                    sample *= (1 - intensityFactor * 0.8);
                }
            }
            
            // Preserve bass if enabled
            if (preserveBass && i > 0) {
                const bassComponent = inputData[i] * 0.2;
                sample += bassComponent;
            }
            
            outputData[i] = Math.max(-1, Math.min(1, sample));
        }
    }
    
    progressText.textContent = 'Processing complete...';
    progressBarFill.style.width = '90%';
    await new Promise(resolve => setTimeout(resolve, 200));
    
    return processedBuffer;
}

// UI state management
function showAudioPlayer() {
    audioPlayerSection.style.display = 'block';
    audioPlayerSection.classList.add('fade-in');
}

function showProcessingOptions() {
    processingSection.style.display = 'block';
    processingSection.classList.add('fade-in');
}

function hideProcessingOptions() {
    processingSection.style.display = 'none';
}

function showProgressSection() {
    progressSection.style.display = 'block';
    progressSection.classList.add('fade-in');
}

function hideProgressSection() {
    progressSection.style.display = 'none';
}

function showResult(processedBuffer) {
    hideProgressSection();
    resultSection.style.display = 'block';
    resultSection.classList.add('fade-in');
    
    // Clean up previous blob URLs to prevent memory leaks
    if (window.processedAudioUrl) {
        URL.revokeObjectURL(window.processedAudioUrl);
    }
    
    // Store the processed buffer globally for playback and download
    window.processedAudioBuffer = processedBuffer;
    
    if (processedBuffer) {
        try {
            // Create blob for download but use Web Audio API for playback
            const blob = audioBufferToWav(processedBuffer);
            const url = URL.createObjectURL(blob);
            
            // Store for download
            window.processedAudioBlob = blob;
            window.processedAudioUrl = url;
            
            // Replace the HTML audio element with a custom player
            setupCustomAudioPlayer(processedBuffer);
            
            showNotification('Vocal removal completed! Use the player below to preview your instrumental track.', 'success');
            
        } catch (error) {
            console.error('Error creating audio blob:', error);
            showNotification('Error creating audio file. Please try again.', 'error');
        }
    }
}

function setupCustomAudioPlayer(buffer) {
    // Hide the default audio element and create custom controls
    resultAudio.style.display = 'none';
    
    // Create custom player container
    let customPlayer = document.getElementById('customAudioPlayer');
    if (!customPlayer) {
        customPlayer = document.createElement('div');
        customPlayer.id = 'customAudioPlayer';
        customPlayer.className = 'custom-audio-player';
        resultAudio.parentNode.insertBefore(customPlayer, resultAudio);
    }
    
    customPlayer.innerHTML = `
        <div class="custom-player-controls">
            <button class="custom-play-btn" id="customPlayBtn">
                <i class="fas fa-play"></i>
            </button>
            <div class="custom-progress-container">
                <input type="range" id="customProgressBar" min="0" max="100" value="0" class="custom-progress-bar">
                <div class="custom-time-display">
                    <span id="customCurrentTime">0:00</span>
                    <span id="customDuration">${formatTime(buffer.duration)}</span>
                </div>
            </div>
            <div class="custom-volume-control">
                <i class="fas fa-volume-up"></i>
                <input type="range" id="customVolumeSlider" min="0" max="100" value="50" class="custom-volume-slider">
            </div>
        </div>
    `;
    
    // Set up custom player functionality
    setupCustomPlayerEvents(buffer);
}

function setupCustomPlayerEvents(buffer) {
    const customPlayBtn = document.getElementById('customPlayBtn');
    const customProgressBar = document.getElementById('customProgressBar');
    const customVolumeSlider = document.getElementById('customVolumeSlider');
    const customCurrentTime = document.getElementById('customCurrentTime');
    
    let isCustomPlaying = false;
    let customAudioSource = null;
    let customStartTime = 0;
    let customCurrentTimeValue = 0;
    let customAnimationId = null;
    
    customPlayBtn.addEventListener('click', () => {
        if (isCustomPlaying) {
            pauseCustomAudio();
        } else {
            playCustomAudio();
        }
    });
    
    customProgressBar.addEventListener('input', () => {
        customCurrentTimeValue = (customProgressBar.value / 100) * buffer.duration;
        customCurrentTime.textContent = formatTime(customCurrentTimeValue);
        if (isCustomPlaying) {
            pauseCustomAudio();
            playCustomAudio();
        }
    });
    
    customVolumeSlider.addEventListener('input', () => {
        // Volume will be applied on next play
    });
    
    function playCustomAudio() {
        try {
            if (customAudioSource) {
                customAudioSource.stop();
            }
            
            customAudioSource = audioContext.createBufferSource();
            customAudioSource.buffer = buffer;
            
            const gainNode = audioContext.createGain();
            gainNode.gain.value = customVolumeSlider.value / 100;
            
            customAudioSource.connect(gainNode);
            gainNode.connect(audioContext.destination);
            
            customAudioSource.start(0, customCurrentTimeValue);
            isCustomPlaying = true;
            customPlayBtn.innerHTML = '<i class="fas fa-pause"></i>';
            
            customStartTime = audioContext.currentTime - customCurrentTimeValue;
            startCustomTimeUpdate();
            
            customAudioSource.onended = () => {
                if (customCurrentTimeValue >= buffer.duration) {
                    customCurrentTimeValue = 0;
                    customProgressBar.value = 0;
                }
                pauseCustomAudio();
            };
            
        } catch (error) {
            console.error('Error playing custom audio:', error);
            showNotification('Error playing audio. The vocal removal was successful, but playback failed.', 'warning');
        }
    }
    
    function pauseCustomAudio() {
        if (customAudioSource) {
            customAudioSource.stop();
            customAudioSource = null;
        }
        isCustomPlaying = false;
        customPlayBtn.innerHTML = '<i class="fas fa-play"></i>';
        stopCustomTimeUpdate();
    }
    
    function startCustomTimeUpdate() {
        function updateTime() {
            if (isCustomPlaying) {
                customCurrentTimeValue = audioContext.currentTime - customStartTime;
                if (customCurrentTimeValue >= buffer.duration) {
                    customCurrentTimeValue = buffer.duration;
                    pauseCustomAudio();
                    return;
                }
                
                customProgressBar.value = (customCurrentTimeValue / buffer.duration) * 100;
                customCurrentTime.textContent = formatTime(customCurrentTimeValue);
                customAnimationId = requestAnimationFrame(updateTime);
            }
        }
        updateTime();
    }
    
    function stopCustomTimeUpdate() {
        if (customAnimationId) {
            cancelAnimationFrame(customAnimationId);
        }
    }
}

function changeFile() {
    // Reset everything
    pauseAudio();
    audioBuffer = null;
    currentTime = 0;
    duration = 0;
    
    // Clean up blob URLs to prevent memory leaks
    if (window.processedAudioUrl) {
        URL.revokeObjectURL(window.processedAudioUrl);
        window.processedAudioUrl = null;
        window.processedAudioBlob = null;
        window.processedAudioBuffer = null;
    }
    
    // Reset audio elements
    if (resultAudio.src) {
        resultAudio.src = '';
        resultAudio.load();
        resultAudio.style.display = 'block'; // Show default audio element again
    }
    
    // Remove custom audio player if it exists
    const customPlayer = document.getElementById('customAudioPlayer');
    if (customPlayer) {
        customPlayer.remove();
    }
    
    // Hide sections
    audioPlayerSection.style.display = 'none';
    processingSection.style.display = 'none';
    progressSection.style.display = 'none';
    resultSection.style.display = 'none';
    
    // Reset file input
    audioFile.value = '';
    fileName.textContent = 'No file selected';
    
    // Reset progress indicators
    progressBar.value = 0;
    progressBarFill.style.width = '0%';
    progressText.textContent = '';
    
    showNotification('Ready to select a new file', 'info');
}

function downloadResult() {
    if (window.processedAudioUrl) {
        const outputFormat = document.getElementById('outputFormat').value;
        const originalFileName = fileName.textContent.replace(/\.[^/.]+$/, ""); // Remove extension
        const downloadFileName = `${originalFileName}_instrumental.${outputFormat}`;
        
        const a = document.createElement('a');
        a.href = window.processedAudioUrl;
        a.download = downloadFileName;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        showNotification(`Instrumental track downloaded as ${downloadFileName}!`, 'success');
    } else {
        showNotification('No processed audio available for download', 'error');
    }
}

function processAnother() {
    changeFile();
}

// Utility functions
function audioBufferToWav(buffer) {
    try {
        const length = buffer.length;
        const numberOfChannels = buffer.numberOfChannels;
        const sampleRate = buffer.sampleRate;
        
        // Calculate the size of the WAV file
        const bytesPerSample = 2; // 16-bit
        const dataSize = length * numberOfChannels * bytesPerSample;
        const headerSize = 44;
        const fileSize = headerSize + dataSize;
        
        const arrayBuffer = new ArrayBuffer(fileSize);
        const view = new DataView(arrayBuffer);
        
        // WAV header
        const writeString = (offset, string) => {
            for (let i = 0; i < string.length; i++) {
                view.setUint8(offset + i, string.charCodeAt(i));
            }
        };
        
        // RIFF chunk descriptor
        writeString(0, 'RIFF');
        view.setUint32(4, fileSize - 8, true); // File size - 8
        writeString(8, 'WAVE');
        
        // fmt sub-chunk
        writeString(12, 'fmt ');
        view.setUint32(16, 16, true); // Sub-chunk size
        view.setUint16(20, 1, true); // Audio format (PCM)
        view.setUint16(22, numberOfChannels, true);
        view.setUint32(24, sampleRate, true);
        view.setUint32(28, sampleRate * numberOfChannels * bytesPerSample, true); // Byte rate
        view.setUint16(32, numberOfChannels * bytesPerSample, true); // Block align
        view.setUint16(34, 16, true); // Bits per sample
        
        // data sub-chunk
        writeString(36, 'data');
        view.setUint32(40, dataSize, true);
        
        // Convert audio data to 16-bit PCM
        let offset = 44;
        for (let i = 0; i < length; i++) {
            for (let channel = 0; channel < numberOfChannels; channel++) {
                let sample = buffer.getChannelData(channel)[i];
                
                // Clamp sample to [-1, 1] range
                sample = Math.max(-1, Math.min(1, sample));
                
                // Convert to 16-bit signed integer
                const intSample = sample < 0 ? sample * 0x8000 : sample * 0x7FFF;
                view.setInt16(offset, intSample, true);
                offset += 2;
            }
        }
        
        return new Blob([arrayBuffer], { type: 'audio/wav' });
    } catch (error) {
        console.error('Error converting audio buffer to WAV:', error);
        throw new Error('Failed to convert audio to WAV format');
    }
}

function showNotification(message, type = 'info') {
    // Create notification element
    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;
    notification.textContent = message;
    
    // Style the notification
    Object.assign(notification.style, {
        position: 'fixed',
        top: '20px',
        right: '20px',
        padding: '15px 20px',
        borderRadius: '8px',
        color: 'white',
        fontWeight: '500',
        zIndex: '1000',
        maxWidth: '300px',
        boxShadow: '0 4px 12px rgba(0,0,0,0.15)',
        transform: 'translateX(100%)',
        transition: 'transform 0.3s ease'
    });
    
    // Set background color based on type
    const colors = {
        success: '#4CAF50',
        error: '#f44336',
        info: '#2196F3',
        warning: '#ff9800'
    };
    notification.style.backgroundColor = colors[type] || colors.info;
    
    document.body.appendChild(notification);
    
    // Animate in
    setTimeout(() => {
        notification.style.transform = 'translateX(0)';
    }, 100);
    
    // Remove after 3 seconds
    setTimeout(() => {
        notification.style.transform = 'translateX(100%)';
        setTimeout(() => {
            if (notification.parentNode) {
                notification.parentNode.removeChild(notification);
            }
        }, 300);
    }, 3000);
}

// Keyboard shortcuts
document.addEventListener('keydown', function(e) {
    if (e.code === 'Space' && audioBuffer) {
        e.preventDefault();
        togglePlayPause();
    }
});

// Handle audio context resume (required by some browsers)
document.addEventListener('click', function() {
    if (audioContext && audioContext.state === 'suspended') {
        audioContext.resume();
    }
}, { once: true });