import os
import time
import pandas as pd
from pathlib import Path
from PIL import Image
import google.generativeai as genai
from dotenv import load_dotenv
from tqdm import tqdm
import json

# Load environment variables
load_dotenv()

# Configure Gemini API
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
if not GEMINI_API_KEY:
    raise ValueError("Please set GEMINI_API_KEY in .env file")

genai.configure(api_key=GEMINI_API_KEY)

# Initialize the model
model = genai.GenerativeModel('gemini-1.5-flash')

# Configuration
IMAGES_FOLDER = "images"
OUTPUT_EXCEL = "disaster_analysis_results.xlsx"
BATCH_SIZE = 10  # Process in batches to handle rate limits
DELAY_BETWEEN_REQUESTS = 1  # seconds

# Prompt for image analysis
ANALYSIS_PROMPT = """Analyze this disaster image and provide:
1. A concise one-line description (max 15 words)
2. 5-7 relevant social media hashtags (include #disaster and specific types)
3. Disaster type classification (choose ONE from: Earthquake, Flood, Fire, Hurricane, Tornado, Landslide, Tsunami, Volcanic, Drought, Industrial, Accident, Other)

Format your response EXACTLY as JSON:
{
    "description": "one line description here",
    "hashtags": "#disaster #specific #tags #here",
    "disaster_type": "DisasterType"
}

Be specific and accurate based on what you see in the image."""


def process_image(image_path):
    """Process a single image and extract disaster information"""
    try:
        # Open and verify image
        img = Image.open(image_path)
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Generate analysis
        response = model.generate_content([ANALYSIS_PROMPT, img])
        
        # Parse response
        response_text = response.text.strip()
        
        # Try to extract JSON from response
        if '```json' in response_text:
            response_text = response_text.split('```json')[1].split('```')[0].strip()
        elif '```' in response_text:
            response_text = response_text.split('```')[1].split('```')[0].strip()
        
        # Parse JSON
        result = json.loads(response_text)
        
        return {
            'success': True,
            'description': result.get('description', 'No description'),
            'hashtags': result.get('hashtags', ''),
            'disaster_type': result.get('disaster_type', 'Other')
        }
        
    except json.JSONDecodeError as e:
        # If JSON parsing fails, try to extract info manually
        try:
            lines = response.text.strip().split('\n')
            description = ""
            hashtags = ""
            disaster_type = "Other"
            
            for line in lines:
                line = line.strip()
                if 'description' in line.lower() and ':' in line:
                    description = line.split(':', 1)[1].strip().strip('"').strip(',')
                elif 'hashtag' in line.lower() and ':' in line:
                    hashtags = line.split(':', 1)[1].strip().strip('"').strip(',')
                elif 'disaster_type' in line.lower() and ':' in line:
                    disaster_type = line.split(':', 1)[1].strip().strip('"').strip(',')
            
            return {
                'success': True,
                'description': description if description else response.text[:100],
                'hashtags': hashtags,
                'disaster_type': disaster_type
            }
        except:
            return {
                'success': False,
                'description': f'Error parsing: {str(e)}',
                'hashtags': '',
                'disaster_type': 'Other'
            }
    
    except Exception as e:
        return {
            'success': False,
            'description': f'Error: {str(e)}',
            'hashtags': '',
            'disaster_type': 'Other'
        }


def main():
    """Main function to process all images"""
    print("🚀 Disaster Image Analysis Agent Starting...")
    print(f"📁 Scanning images folder: {IMAGES_FOLDER}")
    
    # Get all image files
    images_path = Path(IMAGES_FOLDER)
    image_files = list(images_path.glob('*.jpg')) + list(images_path.glob('*.jpeg')) + \
                  list(images_path.glob('*.png')) + list(images_path.glob('*.JPG'))
    
    if not image_files:
        print("❌ No images found in the images folder!")
        return
    
    print(f"✅ Found {len(image_files)} images to process")
    
    # Prepare results list
    results = []
    
    # Process images with progress bar
    print("\n🔄 Processing images...")
    for idx, image_file in enumerate(tqdm(image_files, desc="Analyzing images")):
        # Process image
        result = process_image(image_file)
        
        # Add to results
        results.append({
            'Image Name': image_file.name,
            'Description with Tags': f"{result['description']} {result['hashtags']}",
            'Disaster Type': result['disaster_type'],
            'Status': 'Success' if result['success'] else 'Failed'
        })
        
        # Rate limiting - add delay between requests
        if (idx + 1) % BATCH_SIZE == 0:
            time.sleep(DELAY_BETWEEN_REQUESTS)
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Save to Excel
    print(f"\n💾 Saving results to {OUTPUT_EXCEL}...")
    df.to_excel(OUTPUT_EXCEL, index=False, engine='openpyxl')
    
    # Print statistics
    print("\n" + "="*60)
    print("📊 ANALYSIS COMPLETE!")
    print("="*60)
    print(f"✅ Successfully processed: {df['Status'].value_counts().get('Success', 0)} images")
    print(f"❌ Failed: {df['Status'].value_counts().get('Failed', 0)} images")
    print(f"📄 Results saved to: {OUTPUT_EXCEL}")
    
    # Show disaster type distribution
    print("\n🏷️  Disaster Type Distribution:")
    print(df['Disaster Type'].value_counts().to_string())
    
    print("\n✨ First 5 results preview:")
    print(df[['Image Name', 'Description with Tags', 'Disaster Type']].head().to_string())
    print("\n🎉 Done! Check the Excel file for complete results.")


if __name__ == "__main__":
    main()
