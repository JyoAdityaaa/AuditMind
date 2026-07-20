import re
import os
import uuid
import collections
from typing import List, Dict, Any

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

def table_to_markdown(table: List[List[Any]]) -> str:
    """
    Converts a 2D list table into a clean Markdown table string.
    """
    if not table or not table[0]:
        return ""
    
    # Clean up cell values: remove newlines, strip spaces
    headers = [str(cell or "").strip().replace("\n", " ") for cell in table[0]]
    md_rows = []
    
    # Header line
    md_rows.append("| " + " | ".join(headers) + " |")
    # Alignment separator
    md_rows.append("| " + " | ".join(["---"] * len(headers)) + " |")
    
    # Data lines
    for row in table[1:]:
        # Align row columns with header count
        cells = [str(cell or "").strip().replace("\n", " ") for cell in row]
        if len(cells) < len(headers):
            cells += [""] * (len(headers) - len(cells))
        elif len(cells) > len(headers):
            cells = cells[:len(headers)]
        md_rows.append("| " + " | ".join(cells) + " |")
        
    return "\n".join(md_rows)

def group_chars_into_lines(chars: List[Dict[str, Any]], tolerance: float = 3.0) -> List[Dict[str, Any]]:
    """
    Groups characters sharing roughly the same vertical 'top' coordinate into lines.
    Reconstructs text with spacing and determines average font size and boldness.
    """
    if not chars:
        return []
        
    # Sort characters vertically
    chars_sorted = sorted(chars, key=lambda c: c['top'])
    lines = []
    current_line = []
    current_top = None
    
    for c in chars_sorted:
        if current_top is None:
            current_top = c['top']
            current_line.append(c)
        elif abs(c['top'] - current_top) <= tolerance:
            current_line.append(c)
        else:
            lines.append(current_line)
            current_line = [c]
            current_top = c['top']
            
    if current_line:
        lines.append(current_line)
        
    line_data = []
    for line in lines:
        # Sort characters horizontally
        line.sort(key=lambda c: c['x0'])
        
        line_text = ""
        last_x1 = None
        for c in line:
            # Reconstruct spaces based on x-coordinate gaps
            if last_x1 is not None and (c['x0'] - last_x1) > 3.0:
                line_text += " "
            line_text += c['text']
            last_x1 = c['x1']
            
        sizes = [c['size'] for c in line if 'size' in c]
        avg_size = sum(sizes) / len(sizes) if sizes else 10.0
        
        is_bold = False
        for c in line:
            font_name = str(c.get('fontname', '')).lower()
            if any(k in font_name for k in ['bold', 'heavy', 'black']):
                is_bold = True
                break
                
        line_data.append({
            'text': line_text.strip(),
            'size': avg_size,
            'is_bold': is_bold,
            'top': line[0]['top'],
            'bbox': [min(c['x0'] for c in line), min(c['top'] for c in line), max(c['x1'] for c in line), max(c['bottom'] for c in line)]
        })
        
    return line_data

def split_text_recursively(text: str, max_chars: int, overlap_chars: int) -> List[str]:
    """
    Splits long section texts recursively at sentence or word boundaries if they exceed max_chars.
    """
    if len(text) <= max_chars:
        return [text]
        
    # Split by sentence endings
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current = ""
    
    for sent in sentences:
        if not current:
            current = sent
        elif len(current) + len(sent) + 1 <= max_chars:
            current = current + " " + sent
        else:
            chunks.append(current)
            # Carry forward overlap
            current = current[-overlap_chars:] + " " + sent if len(current) > overlap_chars else sent
            
    if current:
        chunks.append(current)
        
    return chunks

def split_markdown_table(md_table: str, max_chars: int) -> List[str]:
    """
    Splits a markdown table by complete rows if it exceeds max_chars,
    ensuring the header (first two lines) is included in every chunk.
    """
    if len(md_table) <= max_chars:
        return [md_table]
        
    lines = md_table.strip().split('\n')
    # If the table doesn't even have data rows, just return it
    if len(lines) <= 2:
        return [md_table]
        
    header = lines[0] + "\n" + lines[1]
    
    chunks = []
    current_chunk = header
    
    for row in lines[2:]:
        # If adding the row exceeds max_chars (and we already have some data rows)
        if len(current_chunk) + len(row) + 1 > max_chars and current_chunk != header:
            chunks.append(current_chunk)
            current_chunk = header + "\n" + row
        else:
            current_chunk += "\n" + row
            
    if current_chunk != header:
        chunks.append(current_chunk)
        
    return chunks

def chunk_pdf(file_path: str, max_chars: int = 1200, overlap_chars: int = 150) -> List[Dict[str, Any]]:
    """
    Parses a PDF using layout-aware styling heuristics and table-to-markdown extraction.
    """
    if not pdfplumber:
        # Fallback to plain text reading if pdfplumber is not available
        return chunk_plaintext(file_path, max_chars, overlap_chars)
        
    filename = os.path.basename(file_path)
    chunks = []
    
    with pdfplumber.open(file_path) as pdf:
        current_section = "Introduction/Header"
        section_start_page = 1
        section_accumulator = []
        section_bboxes = []
        
        for page_idx, page in enumerate(pdf.pages):
            page_num = page_idx + 1
            
            # 1. Extract and format tables
            table_bboxes = []
            markdown_tables = []
            
            try:
                tables = page.find_tables()
                for t in tables:
                    table_bboxes.append(t.bbox)
                    extracted = t.extract()
                    if extracted:
                        md = table_to_markdown(extracted)
                        if md:
                            markdown_tables.append(md)
            except Exception as e:
                # Defensive logging, don't crash
                print(f"Table extraction failed on page {page_num}: {e}")
                
            # 2. Extract non-table characters to analyze styling
            def is_inside_any_table(c):
                x0, top, x1, bottom = c['x0'], c['top'], c['x1'], c['bottom']
                for bbox in table_bboxes:
                    bx0, btop, bx1, bbottom = bbox
                    if x0 >= bx0 - 2 and x1 <= bx1 + 2 and top >= btop - 2 and bottom <= bbottom + 2:
                        return True
                return False
                
            non_table_chars = [c for c in page.chars if not is_inside_any_table(c)]
            
            # Calculate dynamic baseline font size for page
            sizes = [c['size'] for c in non_table_chars if 'size' in c]
            avg_font_size = sum(sizes) / len(sizes) if sizes else 10.0
            
            # Reconstruct lines
            lines = group_chars_into_lines(non_table_chars)
            
            # 3. Process lines to identify headers & build sections
            for line in lines:
                text = line['text']
                if not text:
                    continue
                    
                # Header heuristics:
                # - Matches numbered/labeled header patterns
                # - Or font size is significantly larger than average page font
                # - Or it is bold, short, and starts with capital letter
                is_header_pattern = bool(re.match(r'^(Section\s+\d+|[0-9]+(\.[0-9]+)*\s+[A-Za-z])', text, re.IGNORECASE))
                is_header_size = (line['size'] > avg_font_size + 1.5) and (len(text) < 80)
                is_header_bold = line['is_bold'] and (len(text) < 80) and text[0].isupper()
                
                if is_header_pattern or is_header_size or is_header_bold:
                    # Flush previous section before starting a new one
                    if section_accumulator:
                        section_text = "\n".join(section_accumulator)
                        # Split recursively if too large
                        sub_chunks = split_text_recursively(section_text, max_chars, overlap_chars)
                        for chunk in sub_chunks:
                            chunks.append({
                                'chunk_id': str(uuid.uuid4()),
                                'text': f"[Document: {filename} | Section: {current_section} | Page: {section_start_page}]\n\n{chunk}",
                                'embed_text': chunk,
                                'source_file': filename,
                                'section': current_section,
                                'page': section_start_page,
                                'bbox': section_bboxes.copy()
                            })
                        section_accumulator = []
                        section_bboxes = []
                        
                    current_section = text
                    section_start_page = page_num
                    section_bboxes.append(line.get('bbox'))
                else:
                    section_accumulator.append(text)
                    section_bboxes.append(line.get('bbox'))
                    
            # 4. Process tables independently for the current page/section
            for i, md_table in enumerate(markdown_tables):
                # Flush the prose accumulator FIRST before processing the table
                if section_accumulator:
                    section_text = "\n".join(section_accumulator)
                    sub_chunks = split_text_recursively(section_text, max_chars, overlap_chars)
                    for chunk in sub_chunks:
                        chunks.append({
                            'chunk_id': str(uuid.uuid4()),
                            'text': f"[Document: {filename} | Section: {current_section} | Page: {section_start_page}]\n\n{chunk}",
                            'embed_text': chunk,
                            'source_file': filename,
                            'section': current_section,
                            'page': section_start_page,
                            'bbox': section_bboxes.copy()
                        })
                    section_accumulator = []
                    section_bboxes = []
                    
                # Now split and append the table in isolation
                table_chunks = split_markdown_table(md_table, max_chars)
                table_bbox = [table_bboxes[i]] if i < len(table_bboxes) else []
                for chunk in table_chunks:
                    chunks.append({
                        'chunk_id': str(uuid.uuid4()),
                        'text': f"[Document: {filename} | Section: {current_section} | Page: {section_start_page}]\n\n{chunk}",
                        'embed_text': chunk,
                        'source_file': filename,
                        'section': current_section,
                        'page': section_start_page,
                        'bbox': table_bbox
                    })
                
        # Flush final accumulated section text
        if section_accumulator:
            section_text = "\n".join(section_accumulator)
            sub_chunks = split_text_recursively(section_text, max_chars, overlap_chars)
            for chunk in sub_chunks:
                chunks.append({
                    'chunk_id': str(uuid.uuid4()),
                    'text': f"[Document: {filename} | Section: {current_section} | Page: {section_start_page}]\n\n{chunk}",
                    'embed_text': chunk,
                    'source_file': filename,
                    'section': current_section,
                    'page': section_start_page,
                    'bbox': section_bboxes.copy()
                })
                
    return chunks

def chunk_plaintext(file_path: str, max_chars: int = 1200, overlap_chars: int = 150) -> List[Dict[str, Any]]:
    """
    Alternative chunker for plain text files (.txt). Detects section headers using regex patterns.
    """
    filename = os.path.basename(file_path)
    chunks = []
    
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
        
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', content) if p.strip()]
    
    current_section = "Header"
    section_start_block = 1
    section_accumulator = []
    
    for idx, para in enumerate(paragraphs):
        # Plain text header heuristics: check if single-line paragraph matches numbered sections
        lines = para.split('\n')
        is_header = False
        if len(lines) == 1 and len(para) < 100:
            if re.match(r'^(Section\s+\d+|[0-9]+(\.[0-9]+)*\s+[A-Za-z])', para, re.IGNORECASE):
                is_header = True
                
        if is_header:
            if section_accumulator:
                section_text = "\n\n".join(section_accumulator)
                sub_chunks = split_text_recursively(section_text, max_chars, overlap_chars)
                for chunk in sub_chunks:
                    chunks.append({
                        'chunk_id': str(uuid.uuid4()),
                        'text': f"[Document: {filename} | Section: {current_section} | Block: {section_start_block}]\n\n{chunk}",
                        'embed_text': chunk,
                        'source_file': filename,
                        'section': current_section,
                        'page': section_start_block
                    })
                section_accumulator = []
            current_section = para
            section_start_block = idx + 1
        else:
            section_accumulator.append(para)
            
    if section_accumulator:
        section_text = "\n\n".join(section_accumulator)
        sub_chunks = split_text_recursively(section_text, max_chars, overlap_chars)
        for chunk in sub_chunks:
            chunks.append({
                'chunk_id': str(uuid.uuid4()),
                'text': f"[Document: {filename} | Section: {current_section} | Block: {section_start_block}]\n\n{chunk}",
                'embed_text': chunk,
                'source_file': filename,
                'section': current_section,
                'page': section_start_block
            })
            
    return chunks

def chunk_document(file_path: str, max_chars: int = 1200, overlap_chars: int = 150) -> List[Dict[str, Any]]:
    """
    Routing chunker that automatically picks PDF layout chunking or plaintext chunking based on extension.
    """
    if file_path.lower().endswith('.pdf'):
        return chunk_pdf(file_path, max_chars, overlap_chars)
    else:
        return chunk_plaintext(file_path, max_chars, overlap_chars)
