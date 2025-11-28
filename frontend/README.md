# Frontend - Talk To Me

React + TypeScript + Vite frontend for sign language recognition.

## Setup

1. Install dependencies:
```bash
npm install
```

2. Create a `.env` file (see `.env.example`):
```bash
VITE_API_URL=http://localhost:8000
```

## Running

Start the development server:

```bash
npm run dev
```

The app will be available at `http://localhost:5173`

## Build

Build for production:

```bash
npm run build
```

## Features

- **Camera Access**: Uses WebRTC to access your webcam
- **Real-time Prediction**: Sends frames to backend API for gesture recognition
- **Text-to-Speech**: Speaks recognized gestures aloud using Web Speech API
- **Modern UI**: Clean, responsive interface built with Tailwind CSS

## Usage

1. Allow camera access when prompted
2. Perform sign language gestures in front of the camera
3. The recognized gesture will appear as text
4. Enable/disable text-to-speech with the toggle button

## Notes

- Make sure the backend API is running (see `backend/README.md`)
- Camera access requires HTTPS in production (HTTP is fine for localhost)
- Text-to-speech requires browser support (most modern browsers support it)

