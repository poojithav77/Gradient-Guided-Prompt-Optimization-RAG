MEMBER 3 - OPENROUTER VERSION

1. Put member3_optimizer.py, requirements.txt, .env.example and
   judge_results.jsonl in the SAME folder.
2. Create .env by copying .env.example.
3. Put your OpenRouter key after OPENROUTER_API_KEY= in .env.
4. Install packages:
       pip install -r requirements.txt
5. Run a two-record test:
       $env:RAG_LIMIT="2"
       python member3_optimizer.py

The script writes results/optimized_prompts.json and
results/iteration_logs.jsonl.

Do not share or commit .env. The script optimizes prompts; it does not
rerun the RAG generator or calculate new EM/F1 scores.
