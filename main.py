import kivy
from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.camera import Camera
from kivy.uix.scrollview import ScrollView
from kivy.clock import Clock
from kivy.logger import Logger
from kivy.uix.image import Image
from kivy.uix.textinput import TextInput
import os
from datetime import datetime
import json
import logging

# Import utilities
from utils import ConfigManager, RequestHandler, PathHandler, InputValidator
from logging_config import setup_logging

# Setup logging
logger = setup_logging("kivy-app")

# Android-specific imports (will be available when built for Android)
try:
    from android.storage import primary_external_storage_path
    from android.permissions import request_permissions, Permission
    ANDROID = True
except ImportError:
    ANDROID = False

kivy.require('2.0.0')


class CameraApp(App):
    def __init__(self):
        super().__init__()
        self.camera_widget = None
        self.main_layout = None
        self.camera_layout = None
        self.display_layout = None
        self.captured_image_widget = None
        self.text_label = None
        self.input_box = None
        self.message_label = None
        self.config_manager = ConfigManager()
        logger.info("CameraApp initialized")
        
    def build(self):
        # Request permissions on Android
        if ANDROID:
            self.request_android_permissions()
        
        # Create main layout
        self.main_layout = BoxLayout(orientation='vertical')
        
        # Create camera view layout
        self.create_camera_view()
        
        # Create display view layout
        self.create_display_view()
        
        # Start with camera view
        self.show_camera_view()
        
        logger.info("App UI built successfully")
        return self.main_layout
    
    def request_android_permissions(self):
        """Request necessary permissions on Android"""
        try:
            request_permissions([Permission.CAMERA])
            logger.info("Requested Android permissions")
        except Exception as e:
            logger.error(f"Permission request failed: {str(e)}")

    def create_camera_view(self):
        """Create the camera view layout"""
        self.camera_layout = BoxLayout(orientation='vertical', padding=10, spacing=10)

        # Initialize camera
        self.init_camera(self.camera_layout)

        # Add TextInput for user message
        self.input_box = TextInput(
            hint_text='Enter the type of product here...',
            size_hint=(1, 0.1),
            multiline=False,
            background_color=(0.1, 0.1, 0.1, 1),
            foreground_color=(1, 1, 1, 1),
            cursor_color=(1, 1, 1, 1)
        )
        self.camera_layout.add_widget(self.input_box)

        # Send button
        send_button = Button(
            text='Send',
            size_hint=(1, 0.1),
            background_color=(0.2, 0.6, 1, 1)
        )
        send_button.bind(on_press=self.on_send_button_click)
        self.camera_layout.add_widget(send_button)

        # Status message label
        self.message_label = Label(
            text='Camera ready. Click Send to capture image.',
            size_hint=(1, 0.1),
            color=(1, 1, 1, 1)
        )
        self.camera_layout.add_widget(self.message_label)
        
        logger.debug("Camera view created")

    def create_display_view(self):
        """Create the display view layout"""
        self.display_layout = BoxLayout(orientation='vertical', padding=10, spacing=10)
        
        # Create image widget for displaying captured image
        self.captured_image_widget = Image(size_hint=(1, 0.4))
        self.display_layout.add_widget(self.captured_image_widget)
        
        # Create scrollable text area
        self.create_scrollable_text_area()
        
        # Create back button
        back_button = Button(
            text='Back to Camera',
            size_hint=(1, 0.1),
            background_color=(0.8, 0.2, 0.2, 1)
        )
        back_button.bind(on_press=self.on_back_button_click)
        self.display_layout.add_widget(back_button)
        
        logger.debug("Display view created")

    def create_scrollable_text_area(self):
        """Create a scrollable text area"""
        scroll = ScrollView(size_hint=(1, 0.5))

        self.text_label = Label(
            text='',
            size_hint_y=None,
            halign='left',
            valign='top',
            color=(1, 1, 1, 1),
            font_size='16sp'
        )

        # Bind text_size to wrap the text based on label width
        self.text_label.bind(
            width=lambda instance, value: setattr(instance, 'text_size', (value, None))
        )

        # Bind height to texture height so it expands and scrolls
        self.text_label.bind(
            texture_size=lambda instance, value: setattr(instance, 'height', value[1])
        )

        scroll.add_widget(self.text_label)
        self.display_layout.add_widget(scroll)

    def show_display_view(self, image_path):
        """Show the display view with captured image"""
        self.main_layout.clear_widgets()
        self.main_layout.add_widget(self.display_layout)

        # Load and display image
        try:
            self.captured_image_widget.source = image_path
            self.captured_image_widget.reload()
            logger.info(f"Image loaded: {image_path}")
        except Exception as e:
            logger.error(f"Error loading image - {str(e)}")
            self.text_label.text = f"Error loading image: {str(e)}"
            return

        # Get user input from the input box
        user_input = self.input_box.text.strip() if self.input_box else ''

        # Validate product type
        validation = InputValidator.validate_product_type(user_input)
        if not validation["is_valid"]:
            logger.warning(f"Product validation failed: {validation['error']}")
            self.text_label.text = f"Error: {validation['error']}"
            return

        # Process with API call
        self.process_image_with_api(image_path, user_input)

    def process_image_with_api(self, image_path: str, product_type: str):
        """Process image with API call with error handling"""
        try:
            # Normalize path
            normalized_path = PathHandler.normalize(image_path)
            logger.info(f"Processing image: {normalized_path} for product: {product_type}")
            
            # Update UI
            self.text_label.text = "Processing... Please wait"
            
            # Get configuration
            endpoint_url = self.config_manager.get("API.endpoint_url")
            timeout = self.config_manager.get("API.request_timeout", 30)
            
            if not endpoint_url:
                raise ValueError("API endpoint not configured")
            
            logger.debug(f"Using endpoint: {endpoint_url} with timeout: {timeout}s")
            
            # Prepare request
            files = {'image': open(normalized_path, "rb")}
            data = {'product': product_type}
            
            # Make API call with RequestHandler (includes retry logic and timeout)
            response = RequestHandler.post(
                endpoint_url,
                files=files,
                data=data,
                timeout=timeout
            )
            
            # Handle response
            if response.get("success"):
                response_data = response.get("data", {})
                answer = response_data.get("answer", "No answer received")
                logger.info("API response received successfully")
                self.text_label.text = answer
            else:
                error_msg = response_data.get("error", "Unknown error occurred")
                logger.error(f"API returned error: {error_msg}")
                self.text_label.text = f"Error: {error_msg}"
                
        except TimeoutError:
            logger.error("Request timeout - server took too long to respond")
            self.text_label.text = (
                "⏱️ Timeout Error:\n\n"
                "The server took too long to process your request.\n"
                "Please check your internet connection and try again."
            )
        except ConnectionError:
            logger.error("Network connection failed")
            self.text_label.text = (
                "🌐 Network Error:\n\n"
                "Failed to connect to the server.\n"
                "Please check your internet connection."
            )
        except ValueError as e:
            logger.error(f"Validation error: {str(e)}")
            self.text_label.text = f"Input Error: {str(e)}"
        except Exception as e:
            logger.exception(f"Unexpected error during processing: {str(e)}")
            self.text_label.text = (
                "❌ Processing Error:\n\n"
                f"{str(e)}\n\n"
                "Please try again with a clear image."
            )

    def show_camera_view(self):
        """Show the camera view"""
        self.main_layout.clear_widgets()
        self.main_layout.add_widget(self.camera_layout)
        logger.debug("Switched to camera view")

    def on_back_button_click(self, instance):
        """Handle back button click - return to camera view"""
        if self.input_box:
            self.input_box.text = ''
        self.show_camera_view()
        if self.message_label:
            self.message_label.text = 'Camera ready. Click Send to capture image.'
        logger.info("Returned to camera view")

    def init_camera(self, layout):
        """Initialize camera - Android compatible version"""
        try:
            self.camera_widget = Camera(
                play=True,
                resolution=(640, 480),
                size_hint=(1, 0.8)
            )
            layout.add_widget(self.camera_widget)
            logger.info("Camera initialized successfully")
            
        except Exception as e:
            logger.error(f"Camera initialization failed: {str(e)}")
            # Create placeholder widget
            self.camera_widget = Label(
                text='Camera not available\nPlease check camera permissions',
                size_hint=(1, 0.8),
                color=(1, 0, 0, 1)
            )
            layout.add_widget(self.camera_widget)

    def get_storage_path(self):
        """Get appropriate storage path for the platform"""
        if ANDROID:
            try:
                return os.path.join(self.user_data_dir, 'images')
            except Exception as e:
                logger.warning(f"Could not get storage path: {str(e)}")
                return os.path.join(self.user_data_dir, 'images')
        else:
            return 'images'

    def on_send_button_click(self, instance):
        """Handle send button click - capture image and show display view"""
        try:
            # Get storage path
            storage_dir = self.get_storage_path()
            
            # Create directory if it doesn't exist
            if not os.path.exists(storage_dir):
                os.makedirs(storage_dir)
            
            # Generate filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(storage_dir, f"captured_{timestamp}.png")
            
            # Capture image using Kivy camera
            if hasattr(self.camera_widget, 'export_to_png'):
                self.camera_widget.export_to_png(filename)
                logger.info(f"Image captured: {filename}")
                
                # Switch to display view
                self.show_display_view(filename)
                
            else:
                raise Exception("Camera widget does not support image capture")
            
        except Exception as e:
            logger.error(f"Error capturing image: {str(e)}")
            if self.message_label:
                self.message_label.text = f"Error: {str(e)}"
                Clock.schedule_once(self.reset_message, 3)

    def reset_message(self, dt):
        """Reset the message label after delay"""
        if self.message_label:
            self.message_label.text = 'Camera ready. Click Send to capture image.'

    def on_stop(self):
        """Cleanup when app closes"""
        logger.info("App stopping - cleaning up")
        super().on_stop()


if __name__ == '__main__':
    CameraApp().run()
