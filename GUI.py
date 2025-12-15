# gui/app.py
import sys
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QLineEdit, QPushButton, 
                             QTextEdit, QSizePolicy, QMessageBox)
from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QFont, QColor, QIcon

# Import the prediction function from the ML module
from ml.predict import predict_email_class

# --- Styles and Constants ---
TITLE_FONT = QFont("Segoe UI", 24, QFont.Bold)
LABEL_FONT = QFont("Segoe UI", 12)
OUTPUT_FONT = QFont("Segoe UI", 18, QFont.Bold)
BUTTON_STYLE = """
    QPushButton {
        background-color: #007ACC;
        color: white;
        border: none;
        padding: 10px 20px;
        border-radius: 5px;
        font-size: 14pt;
    }
    QPushButton:hover {
        background-color: #005A9E;
    }
    QPushButton:disabled {
        background-color: #A0A0A0;
    }
"""
INPUT_STYLE = "border: 1px solid #CCCCCC; padding: 10px; border-radius: 5px;"
WINDOW_WIDTH = 800
WINDOW_HEIGHT = 600

class PhishingDetectorApp(QMainWindow):
    """
    Main application window for the Phishing Email Detector.
    """
    def __init__(self):
        super().__init__()
        self.setWindowTitle("✉️ AI Phishing Email Detector")
        self.setGeometry(100, 100, WINDOW_WIDTH, WINDOW_HEIGHT)
        
        # Check if the model is loaded before setting up the UI
        # This uses the imported state from ml.predict
        from ml.predict import MODEL, VECTORIZER
        self.model_loaded = (MODEL is not None and VECTORIZER is not None)
        
        self._setup_ui()

    def _setup_ui(self):
        """Sets up the professional, modern GUI layout."""
        # Central Widget and Main Layout
        central_widget = QWidget()
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(30, 30, 30, 30)
        main_layout.setSpacing(20)

        # 1. Title
        title_label = QLabel("AI Phishing Email Detector")
        title_label.setFont(TITLE_FONT)
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("color: #007ACC;")
        main_layout.addWidget(title_label)
        
        # 2. Input Label
        input_label = QLabel("Paste Email Body Here:")
        input_label.setFont(LABEL_FONT)
        main_layout.addWidget(input_label)

        # 3. Email Input Text Box
        self.email_input = QTextEdit()
        self.email_input.setFont(LABEL_FONT)
        self.email_input.setStyleSheet(INPUT_STYLE)
        self.email_input.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        main_layout.addWidget(self.email_input, 4) # Give it more vertical space

        # 4. Check Email Button
        self.check_button = QPushButton("Check Email for Phishing")
        self.check_button.setFont(LABEL_FONT)
        self.check_button.setStyleSheet(BUTTON_STYLE)
        self.check_button.setIcon(QIcon(':/icon_search.png')) # Placeholder for a nice icon
        self.check_button.setFixedSize(250, 50)
        self.check_button.clicked.connect(self.check_email)
        
        # Disable button and show warning if model is not loaded
        if not self.model_loaded:
            self.check_button.setEnabled(False)
            self.email_input.setPlaceholderText("MODEL NOT FOUND. Please run ml/train_model.py first!")
        
        # Center the button
        button_container = QHBoxLayout()
        button_container.addStretch(1)
        button_container.addWidget(self.check_button)
        button_container.addStretch(1)
        main_layout.addLayout(button_container)

        # 5. Output Group (Label and Confidence)
        output_label_group = QVBoxLayout()
        output_label_group.setSpacing(10)
        
        # Output Label (Phishing / Legitimate)
        self.result_label = QLabel("Result: Waiting for input...")
        self.result_label.setFont(OUTPUT_FONT)
        self.result_label.setStyleSheet("color: #333333;")
        self.result_label.setAlignment(Qt.AlignCenter)
        output_label_group.addWidget(self.result_label)
        
        # Confidence Percentage
        self.confidence_label = QLabel("Confidence: N/A")
        self.confidence_label.setFont(LABEL_FONT)
        self.confidence_label.setAlignment(Qt.AlignCenter)
        output_label_group.addWidget(self.confidence_label)
        
        main_layout.addLayout(output_label_group)
        main_layout.addStretch(1) # Push everything up
        
        self.setCentralWidget(central_widget)

    def check_email(self):
        """
        Handles the click event for the 'Check Email' button.
        Performs error handling and calls the ML prediction module.
        """
        raw_text = self.email_input.toPlainText().strip()

        # 1. Error Handling: Empty Input
        if not raw_text:
            QMessageBox.warning(self, "Input Error", "Please paste the body of the email into the text box.")
            return

        # 2. Call ML Prediction
        # The ml/predict.py module handles its own model-not-found error state.
        try:
            label, confidence = predict_email_class(raw_text)
        except Exception as e:
            label = "ERROR"
            confidence = 0.0
            QMessageBox.critical(self, "ML Error", f"An unexpected error occurred during prediction: {e}")
            
        # 3. Update GUI
        self._update_output_labels(label, confidence)

    def _update_output_labels(self, label, confidence):
        """Updates the result and confidence labels with proper styling."""
        
        confidence_str = f"{confidence:.2f}%"
        
        # Error or Model not found
        if "Error" in label:
            color = "#A0A0A0"
            result_text = f"Result: {label}"
            confidence_str = "N/A"
        # Phishing
        elif label == 'PHISHING':
            color = "#D93025" # Red
            result_text = "Result: ⚠️ PHISHING EMAIL DETECTED ⚠️"
        # Legitimate
        else: # LEGITIMATE
            color = "#0F9D58" # Green
            result_text = "Result: ✅ LEGITIMATE EMAIL"
            
        # Set text and style
        self.result_label.setText(result_text)
        self.result_label.setStyleSheet(f"color: {color}; font: bold 18pt 'Segoe UI';")
        self.confidence_label.setText(f"Confidence: {confidence_str}")
        self.confidence_label.setStyleSheet("color: #333333; font: 12pt 'Segoe UI';")
        

if __name__ == '__main__':
    # Add a fallback for the icon (PyQt5 needs a resource file or a path, 
    # but we skip that complexity for a copy-paste-ready script)
    # The icon line in _setup_ui can be safely ignored or commented out.
    
    app = QApplication(sys.argv)
    
    # Check if the model is loaded before launching the app, 
    # and provide a command line warning if not.
    from ml.predict import MODEL
    if MODEL is None:
        print("------------------------------------------------------------------")
        print("⚠️ WARNING: The ML model is not found in models/phishing_model.pkl.")
        print("Run 'python ml/train_model.py' to train and save the model first.")
        print("The GUI will launch, but the 'Check Email' button will be disabled.")
        print("------------------------------------------------------------------")
        
    window = PhishingDetectorApp()
    window.show()
    sys.exit(app.exec_())