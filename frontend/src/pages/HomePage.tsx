import { useEffect, useRef, useState } from 'react';
import { CameraView } from '../features/camera/CameraView';
import { PredictionDisplay } from '../features/prediction/PredictionDisplay';
import { useCameraStream } from '../features/camera/useCameraStream';
import { useFrameCapture } from '../features/camera/useFrameCapture';
import { useTextToSpeech } from '../features/tts/useTextToSpeech';
import { usePrediction } from '../features/prediction/usePrediction';
import { resetPredictionBuffer } from '../api/predictionApi';

export function HomePage() {
  const { videoRef } = useCameraStream();
  const [ttsEnabled, setTtsEnabled] = useState(true);
  const [mirrorEnabled, setMirrorEnabled] = useState(true); // Mirror mode (like a mirror)
  const { latestFrame } = useFrameCapture(videoRef, { 
    interval: 150, // Capture more frequently to build sequences faster
    enabled: true,
    mirrored: mirrorEnabled // Flip captured frames if mirror is enabled
  });
  const { label, confidence, isLoading, error, resetPrediction, landmarks } = usePrediction({ 
    imageBase64: latestFrame, 
    enabled: true,
    debounceMs: 200, // Faster predictions for more responsive feedback
    smoothingWindow: 3, // Smaller window for quicker gesture detection
    // Require a higher confidence before we treat a prediction as "real" in the UI.
    // This helps avoid random noise when no clear gesture is present.
    minConfidence: 0.6,
  });

  // Clear the backend prediction buffer when the page mounts so old frames don't dominate.
  useEffect(() => {
    resetPredictionBuffer();
  }, []);
  
  // Text-to-speech hook
  const { isSpeaking } = useTextToSpeech({
    text: label,
    // Only speak when:
    //  - TTS is enabled
    //  - We actually have a label
    //  - The model is reasonably confident about this prediction
    enabled: ttsEnabled && label !== '' && confidence >= 0.7,
    debounceMs: 1000,
  });

  // After speaking a recognized gesture, immediately look for the next one:
  // when speech finishes for a non-empty label, clear prediction + backend buffer.
  const wasSpeakingRef = useRef(false);
  useEffect(() => {
    if (wasSpeakingRef.current && !isSpeaking && label) {
      // Speech just ended for the current label: reset state to detect the next gesture
      resetPrediction();
      resetPredictionBuffer();
    }
    wasSpeakingRef.current = isSpeaking;
  }, [isSpeaking, label, resetPrediction]);

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100 p-4">
      <div className="max-w-7xl mx-auto">
        <header className="text-center mb-8">
          <h1 className="text-4xl font-bold text-gray-800 mb-2">Talk To Me</h1>
          <p className="text-gray-600">Sign Language Recognition System</p>
        </header>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Left: Camera View */}
          <div className="bg-white rounded-lg shadow-lg p-4">
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-xl font-semibold text-gray-700">Camera Feed</h2>
              <label className="flex items-center space-x-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={mirrorEnabled}
                  onChange={(e) => setMirrorEnabled(e.target.checked)}
                  className="w-4 h-4 text-blue-600 rounded focus:ring-blue-500"
                />
                <span className="text-sm text-gray-600">Mirror</span>
              </label>
            </div>
            <div className="aspect-video">
              <CameraView
                videoRef={videoRef}
                mirrored={mirrorEnabled}
                landmarks={landmarks}
              />
            </div>
          </div>

          {/* Right: Prediction Display */}
          <div className="bg-white rounded-lg shadow-lg p-4">
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-xl font-semibold text-gray-700">Recognition</h2>
              <label className="flex items-center space-x-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={ttsEnabled}
                  onChange={(e) => setTtsEnabled(e.target.checked)}
                  className="w-4 h-4 text-blue-600 rounded focus:ring-blue-500"
                />
                <span className="text-sm text-gray-600">Text-to-Speech</span>
              </label>
            </div>
            <PredictionDisplay 
              label={label} 
              confidence={confidence} 
              isLoading={isLoading} 
              error={error} 
            />
          </div>
        </div>

        <footer className="mt-8 text-center text-gray-500 text-sm">
          <p>Perform sign language gestures in front of the camera to see recognition results.</p>
        </footer>
      </div>
    </div>
  );
}

