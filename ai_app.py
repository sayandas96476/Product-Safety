from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
import os
import re
import base64
import mimetypes
import configparser
from huggingface_hub import InferenceClient
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
import logging

from utils import ConfigManager, InputValidator, PathHandler, setup_logging
from logging_config import setup_logging

# Setup logging
logger = setup_logging("ai-app")

# ----------- Load Configuration -----------
config = ConfigManager()

# API Keys
groq_api_key = config.get("groq.api_key")
groq_model = config.get("groq.model_name")
hf_token = config.get("huggingface.api_key")

# Prompts
fine_prompt_text = config.get("prompts.fine_prompt")
disease_prompt_text = config.get("prompts.disease_prompt")
ocr_instruction_text = config.get("prompts.ocr_instruction")

# ----------- FastAPI Setup -----------
app = FastAPI(title="Product Safety API", version="1.0.0")

# ----------- Image to Base64 -----------
def image_to_base64(image_path: str) -> str:
    """Convert image file to base64 data URI."""
    try:
        with open(image_path, "rb") as image_file:
            image_data = image_file.read()
            base64_string = base64.b64encode(image_data).decode('utf-8')
            mime_type, _ = mimetypes.guess_type(image_path)
            mime_type = mime_type or "image/jpeg"
            return f"data:{mime_type};base64,{base64_string}"
    except Exception as e:
        logger.error(f"Failed to convert image to base64: {str(e)}")
        raise


# ----------- OCR Using Hugging Face Model -----------
def ocr(local_image_path: str) -> str:
    """
    Extract ingredients from image using Hugging Face vision model.
    
    Args:
        local_image_path: Path to image file
        
    Returns:
        Extracted ingredients string
        
    Raises:
        ValueError: If image cannot be processed
    """
    try:
        logger.info(f"Starting OCR on image: {local_image_path}")
        
        # Validate image file
        validation = InputValidator.validate_image_file(local_image_path)
        if not validation["is_valid"]:
            logger.warning(f"Image validation failed: {validation['error']}")
            raise ValueError(validation["error"])
        
        base64_image = image_to_base64(local_image_path)
        client = InferenceClient(api_key=hf_token)
        
        logger.debug("Calling Hugging Face Qwen2.5-VL model for OCR")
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
        
        result = completion.choices[0].message["content"]
        
        # Validate OCR output
        validation = InputValidator.validate_ocr_output(result)
        if not validation["is_valid"]:
            logger.warning(f"OCR validation failed: {validation['error']}")
            raise ValueError(validation["error"])
        
        logger.info(f"OCR completed successfully: {len(result)} characters")
        return result
        
    except Exception as e:
        logger.error(f"OCR failed: {str(e)}")
        raise


# ----------- LangChain LLM Setup -----------
try:
    llm = ChatGroq(api_key=groq_api_key, model_name=groq_model)
    
    fine_prompt = PromptTemplate(
        input_variables=["context", "product"],
        template=fine_prompt_text
    )
    disease_prompt = PromptTemplate(
        input_variables=["context"],
        template=disease_prompt_text
    )
    
    fine_chain = LLMChain(llm=llm, prompt=fine_prompt)
    disease_chain = LLMChain(llm=llm, prompt=disease_prompt)
    
    logger.info("LLM chains initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize LLM chains: {str(e)}")
    raise


# ----------- FastAPI Endpoint -----------
@app.post("/generate_answer")
async def generate_answer(image: UploadFile = File(...), product: str = Form(...)):
    """
    Process product image and return safety analysis.
    
    Args:
        image: Product image file
        product: Product category/type
        
    Returns:
        JSON response with answer or error message
    """
    temp_file_path = None
    
    try:
        # Validate product type
        validation = InputValidator.validate_product_type(product)
        if not validation["is_valid"]:
            logger.warning(f"Product validation failed: {validation['error']}")
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": validation["error"]}
            )
        
        logger.info(f"Processing product: {product}")
        
        # Save temporary file
        temp_file_path = f"/tmp/temp_{image.filename}"
        with open(temp_file_path, "wb") as f:
            content = await image.read()
            f.write(content)
        
        logger.debug(f"Image saved to: {temp_file_path}")
        
        try:
            # Step 1: OCR
            logger.info("Step 1/3: Running OCR...")
            ingredient_text = ocr(temp_file_path)
            
            # Step 2: LangChain evaluation - Fine analysis
            logger.info("Step 2/3: Running fine analysis...")
            fine_result = fine_chain.run(context=ingredient_text, product=product)
            
            # Step 3: LangChain evaluation - Disease analysis
            logger.info("Step 3/3: Running disease analysis...")
            disease_result = disease_chain.run(context=fine_result)
            
            # Clean up XML thinking tags (for models that output reasoning)
            final_result = re.sub(
                r"<think>.*?</think>\s*",
                "",
                disease_result,
                flags=re.DOTALL
            )
            
            logger.info("Processing completed successfully")
            return JSONResponse(
                status_code=200,
                content={"success": True, "answer": final_result}
            )
            
        except ValueError as e:
            logger.error(f"Validation error during processing: {str(e)}")
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": str(e)}
            )
        except Exception as e:
            logger.exception(f"Error during analysis: {str(e)}")
            return JSONResponse(
                status_code=500,
                content={"success": False, "error": "Failed to analyze product. Please try again."}
            )
            
    except Exception as e:
        logger.exception(f"Unexpected error in generate_answer: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": "Internal server error"}
        )
    finally:
        # Cleanup temporary file
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
                logger.debug(f"Temp file cleaned up: {temp_file_path}")
            except Exception as e:
                logger.warning(f"Failed to cleanup temp file: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return JSONResponse(
        status_code=200,
        content={"status": "healthy", "service": "Product Safety API"}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
