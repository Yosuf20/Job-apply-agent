import re

def clean(text : str) -> str:
    text = re.sub(r'[*_`#]', '', text)

    # Collapse multiple spaces and line breaks into a single space
    text = re.sub(r'\s+', ' ', text)

    # Remove leading and trailing spaces
    return text.strip()

def numbers(text: str):
    return [int(no) for no in re.findall(r'\d+', text)] 
    