import os
import json
from pathlib import Path
from pypdf import PdfReader
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from agents.extractors import FinancialAnalystSystem

def process_report(pdf_path, super_agent):
    """Handles PDF reading and the single LLM call."""
    try:
        reader = PdfReader(pdf_path)
        # We only need the first page for these summary reports
        raw_text = reader.pages[0].extract_text()

        # The Super Agent handles Extraction, Summarization, and Comparison in 1 hit
        result = super_agent.invoke({"text": raw_text})
        
        return {
            "company_id": pdf_path.stem,
            "data": result 
        }
    except Exception as e:
        return None

def main():
    # 1. Setup
    base_dir = Path(__file__).parent
    report_dir = base_dir / "data" / "financial_reports"
    output_file = base_dir / "output" / "multi_agent_results.json"
    os.makedirs(base_dir / "output", exist_ok=True)

    # 2. Initialize the Combined System
    system = FinancialAnalystSystem(model_name="llama3.2:1b")
    super_agent = system.get_super_agent()
    
    pdf_files = list(report_dir.glob("*.pdf"))
    
    # 3. CPU-Optimized Parallel Logic
    # 2 workers is usually the 'sweet spot' for local CPU LLMs
    MAX_WORKERS = 2 
    results = []

    print(f"🕵️  Combined Agent System starting on {len(pdf_files)} reports...")
    print(f"🚀 Using {MAX_WORKERS} workers on CPU...")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Pass only the super_agent
        futures = [
            executor.submit(process_report, path, super_agent) 
            for path in pdf_files
        ]
        
        for future in tqdm(futures, total=len(pdf_files)):
            res = future.result()
            if res:
                results.append(res)
            
            # Save progress every 20 files (more frequent for CPU runs)
            if len(results) % 20 == 0:
                with open(output_file, 'w') as f:
                    json.dump(results, f, indent=4)

    # 4. Final Save
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"✅ Success! Results saved to: {output_file}")

if __name__ == "__main__":
    main()