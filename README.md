# 📱 Social Media Detector 

# 📱 Social Media Detector is a Flutter app built with Dart that uses an ONNX machine learning model to analyze user-provided text and classify whether it is related to social media. It demonstrates on-device AI, text classification, and real-time predictions without a backend.
🚀 Getting Started

Follow these steps to run the Social Media Detector Flutter app locally.

1. Clone the Repository

git clone <repository-url>
cd social_media_detector

2. Install Dependencies

flutter pub get

3. Check Flutter Setup

Make sure Flutter and the required Android tools are configured correctly:

flutter doctor

4. Connect a Device

Check the available devices:

flutter devices

Start an Android emulator or connect a physical Android device with USB debugging enabled.

5. Run the Application

flutter run

Or run it on a specific device:

flutter run -d <device-id>

6. ONNX Model Configuration

Make sure the ONNX model is included in the project’s assets and declared in pubspec.yaml:

flutter:
  assets:
    - assets/model.onnx

Then fetch the dependencies:

flutter pub get

🔄 Application Flow

Launch App
    ↓
Enter Text
    ↓
ONNX Model
    ↓
Text Classification
    ↓
Social Media Detection Result

🛠️ Troubleshooting

If you encounter Flutter build or cache issues, run:

flutter clean
flutter pub get
flutter run

Note: Replace <repository-url> and <device-id> with the appropriate repository URL and device ID.
