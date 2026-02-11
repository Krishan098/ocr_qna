import streamlit as st
from ocr import initialize_client,prompt,generate_results
from dotenv import load_dotenv
load_dotenv()

def upload_image():
    label='Upload images with questions and answers here'
    files=st.file_uploader(label,type=['jpg','jpeg','png',],accept_multiple_files=True)
    return files


import os
def main():
    api_key=os.getenv("GEMINI_API_KEY")
    client=initialize_client(api_key=api_key)
    st.write("""
        # Structured questions and answer extraction from images.
        - Upload images and get the structured json format; **latex** for mathematical expressions        
         """)
    images=upload_image()
    
    if images:
        bar=st.progress(0)
        total=len(images)
        for idx,i in enumerate(images):
            image_bytes=i.read()
            mime_type=i.type
            result=generate_results(image_bytes,prompt,client,mime_type)
            st.write(f"## Result for: {i.name}")
            st.write(result)
            bar.progress((idx+1)/total)
    else:
        st.info("Please upload images to get started.")
        
if __name__=='__main__':
    main()