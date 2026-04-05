from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
import os
import re
import base64
import mimetypes
import configparser
import logging
from huggingface_hub import InferenceClient
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ----------- Load Configuration -----------
config = configparser.ConfigParser()
config.read("config.ini")

# API Keys - prefer environment variables for security
groq_api_key = os.environ.get("GROQ_API_KEY") or config.get("groq", "api_key")
groq_model = config.get("groq", "model_name")
hf_token = os.environ.get("HF_TOKEN") or config.get("huggingface", "api_key")

# Prompts
fine_prompt_text = config.get("prompts", "fine_prompt")
disease_prompt_text = config.get("prompts", "disease_prompt")
ocr_instruction_text = config.get("prompts", "ocr_instruction")

# ----------- FastAPI Setup -----------
app = FastAPI()

# ----------- Image to Base64 -----------
def image_to_base64(image_path):
    """Convert image file to base64 string with error handling"""
    try:
        if not os.path.exists(image_path):
            logger.error(f"Image file not found: {image_path}")
            return None
            
        with open(image_path, "rb") as image_file:
            image_data = image_file.read()
            base64_string = base64.b64encode(image_data).decode('utf-8')
            mime_type, _ = mimetypes.guess_type(image_path)
            mime_type = mime_type or "image/jpeg"
            return f"data:{mime_type};base64,{base64_string}"
    except IOError as e:
        logger.error(f"Error reading image file: {e}")
        return None
    except Exception as e:
        logger.error(f"Unexpected error in image_to_base64: {e}")
        return None

# ----------- OCR Using Hugging Face Model -----------
def ocr(local_image_path):
    """Perform OCR on image using Hugging Face model with error handling"""
    try:
        base64_image = image_to_base64(local_image_path)
        if not base64_image:
            logger.error("Failed to convert image to base64")
            return None
            
        client = InferenceClient(api_key=hf_token)

        completion = client.chat.completions.create(
            model="Qwen/Qwen2.5-VL-7B-Instruct",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": ocr_instruction_text
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": base64_image}
                        }
                    ]
                }
            ]
        )

        return completion.choices[0].message["content"]
    except Exception as e:
        logger.error(f"Error calling Hugging Face API: {e}")
        return None

# ----------- LangChain LLM Setup -----------
try:
    llm = ChatGroq(api_key=groq_api_key, model_name=groq_model)
    fine_prompt = PromptTemplate(input_variables=["context", "product"], template=fine_prompt_text)
    disease_prompt = PromptTemplate(input_variables=["context"], template=disease_prompt_text)
    fine_chain = LLMChain(llm=llm, prompt=fine_prompt)
    disease_chain = LLMChain(llm=llm, prompt=disease_prompt)
except Exception as e:
    logger.error(f"Error initializing LangChain: {e}")
    fine_chain = None
    disease_chain = None

# ----------- FastAPI Endpoint -----------
@app.post("/generate_answer")
async def generate_answer(image: UploadFile = File(...), product: str = Form(...)):
    """Generate safety answer based on product image and type"""
    
    # Validate product parameter
    if not product or not product.strip():
        return JSONResponse(
            content={"error": "Product type is required"},
            status_code=400
        )
    
    # Validate image
    if not image or not image.filename:
        return JSONResponse(
            content={"error": "Image file is required"},
            status_code=400
        )
    
    temp_file_path = f"/tmp/temp_{image.filename}"
    try:
        # Save uploaded file
        with open(temp_file_path, "wb") as f:
            content = await image.read()
            if not content:
                return JSONResponse(
                    content={"error": "Image file is empty"},
                    status_code=400
                )
            f.write(content)

        # Step 1: OCR
        ingredient_text = ocr(temp_file_path)
        if not ingredient_text:
            return JSONResponse(
                content={"error": "Failed to extract text from image"},
                status_code=500
            )

        # Step 2: LangChain evaluation
        if not fine_chain or not disease_chain:
            return JSONResponse(
                content={"error": "LLM chain not initialized"},
                status_code=500
            )
        
        try:
            fine_result = fine_chain.run(context=ingredient_text, product=product.strip())
            disease_result = disease_chain.run(context=fine_result)
        except Exception as e:
            logger.error(f"Error running LLM chains: {e}")
            return JSONResponse(
                content={"error": "Error processing with AI model"},
                status_code=500
            )

        # Clean up tags
        final_result = re.sub(r"<think>.*?</think>\s*", "", disease_result, flags=re.DOTALL)

        return JSONResponse(content={"answer": final_result})
        
    except IOError as e:
        logger.error(f"File I/O error: {e}")
        return JSONResponse(
            content={"error": "Failed to process image"},
            status_code=500
        )
    except Exception as e:
        logger.error(f"Unexpected error generating answer: {e}")
        return JSONResponse(
            content={"error": "An unexpected error occurred"},
            status_code=500
        )
    finally:
        # Clean up temporary file
        try:
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)
        except Exception as e:
            logger.warning(f"Failed to clean up temporary file: {e}")
