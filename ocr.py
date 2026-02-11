from google import genai
from pydantic import BaseModel, Field
from typing import List, Literal,Optional
from google.genai import types
from dotenv import load_dotenv
import os
import mimetypes
load_dotenv()
def initialize_client(api_key):
    client=genai.Client(api_key=api_key)
    return client
class Question(BaseModel):
    question_no: int = Field(description="The question number or label(e.g., '1','2(a)')")
    question:str = Field(description="Question text extracted from the image, math in LaTex")
    answer:str = Field(description="Answer/solution text extracted, math strictly in LaTex")
class Response(BaseModel):
    exercise: Optional[str]= Field(description="the exercise mentioned, eg. exercise 4.1, then it would be exercise:4.1")
    questions: List[Question] = Field(description="List of extracted questions and answers")

prompt=r"""
You are an expert at extracting mathematics questions and answers from textbook images.
You will be given ONE image that may contain:
- Multiple questions
- Multiple answers
- Mathematical symbols
- Determinants, matrices, proofs, and steps
TASK:
- Read the image carefully from top to bottom.
- Identify EACH question and its corresponding answer.
- Preserve the original question numbering exactly.
- Convert ALL mathematical expressions into LaTeX.
- Determinants: \left| \begin{matrix} a & b \\ c & d \end{matrix} \right|
- Matrices: \begin{pmatrix} a & b \\ c & d \end{pmatrix}
- Use standard LaTeX math notation only.
- Include full step-by-step answers if shown.
- Do NOT merge questions.
- Do NOT invent missing content.
- If text is unreadable, write [UNCLEAR].
STRICT RULES:
- Output ONLY valid JSON
- If the image mentions an exercise (e.g. Exercise 4.1), put it in exercise
- Do not change the field meanings.
- No markdown
- No explanations
- No extra text outside JSON
- LaTeX must be correct and renderable
""" 
def process_image(path:str):
    with open(path,'rb') as f:
        image_bytes=f.read()
    mime_type = mimetypes.guess_type(path)[0] or 'image/jpeg'
    return image_bytes, mime_type
def generate_results(image,prompt,client,mime_type):
    response=client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=[
            prompt,
            types.Part.from_bytes(
                data=image,
                mime_type=mime_type,
            ),
            ],
        config={
            "response_mime_type":"application/json",
            "response_json_schema":Response.model_json_schema(),
        },
    )
    result=Response.model_validate_json(response.text)
    return result
def write_to_file(result):
    with open('output.json','w',encoding='utf-8') as f:
        f.write(result.model_dump_json(indent=2,ensure_ascii=False))
def main():
    api_key=os.getenv('GEMINI_API_KEY')
    client=initialize_client(api_key=api_key)
    image, mime_type=process_image('NCERT-Solutions-for-Class-12-Maths-Chapter-4-Determinants-1.png')
    result=generate_results(image,prompt=prompt,client=client,mime_type=mime_type)
    write_to_file(result)

if __name__=='__main__':
    main()