# Integration Test Prompts for DNABERT_2 MCP Server

## Tool Discovery Tests

### Prompt 1: List All Tools
"What MCP tools are available from DNABERT_2? Give me a brief description of each."

Expected: Should list all 24+ tools with descriptions

### Prompt 2: Tool Details
"Explain how to use the extract_dna_embeddings tool, including all parameters."

Expected: Detailed parameter description and usage examples

## Synchronous Tool Tests

### Prompt 3: Basic DNA Embeddings Extraction
"Use extract_dna_embeddings with input_file='examples/data/dev.csv'"

Expected:
- Tool executes within 60 seconds
- Returns embeddings shape, num_sequences, status
- No errors for valid input

### Prompt 4: Enhanced DNA Embeddings with Memory Estimate
"Use extract_dna_embeddings_v2 on examples/data/dev.csv with estimate_memory=true"

Expected: Memory estimate returned without processing

### Prompt 5: Sequence Similarity Analysis
"Use analyze_sequence_similarity with input_file='examples/data/dev.csv' and visualize=true"

Expected: Similarity matrix, clustering results, PCA plot if available

### Prompt 6: DNA Sequence Prediction
"Use predict_dna_sequences with input_file='examples/data/dev.csv'"

Expected: Predictions for each sequence in dataset

### Prompt 7: Error Handling - Invalid File
"Try running extract_dna_embeddings with input_file='/nonexistent/file.csv'"

Expected: Clear error message "Input file not found"

### Prompt 8: Error Handling - Invalid Parameters
"Run extract_dna_embeddings_v2 with input_file='examples/data/dev.csv' and pooling='invalid_pooling'"

Expected: Error or default to valid pooling strategy

## Submit API Tests (Long-Running Tasks)

### Prompt 9: Submit DNA Embeddings Job
"Submit a DNA embeddings extraction job using submit_dna_embeddings with input_file='examples/data/dev.csv'"

Expected Response:
```json
{
  "status": "submitted",
  "job_id": "abc12345",
  "message": "Job submitted. Use get_job_status('abc12345') to check progress."
}
```

### Prompt 10: Check Job Status
"Check the status of job abc12345"

Expected Response:
```json
{
  "job_id": "abc12345",
  "status": "running|completed|failed",
  "submitted_at": "2024-01-01T12:00:00",
  "started_at": "2024-01-01T12:00:05",
  "metadata": {...}
}
```

### Prompt 11: Get Job Results
"Get the results for completed job abc12345"

Expected: Full results dictionary with embeddings data

### Prompt 12: View Job Logs
"Show me the last 20 lines of logs for job abc12345"

Expected: Recent log entries from job execution

### Prompt 13: List All Jobs
"List all submitted jobs and their current status"

Expected: Array of jobs with status, timestamps

### Prompt 14: Cancel Running Job
"Cancel the running job xyz98765"

Expected: Confirmation of cancellation

### Prompt 15: Submit Classification Job
"Submit a DNA classification training job using submit_dna_classification with input_dir='examples/data/' and epochs=1"

Expected: Job submitted with tracking ID

## Batch Processing Tests

### Prompt 16: Batch Embeddings
"Process multiple files in batch using submit_batch_dna_embeddings: ['examples/data/dev.csv', 'examples/data/test.csv']"

Expected: Batch job created processing multiple files

### Prompt 17: Batch Analysis
"Submit batch sequence analysis with sequence_files=['examples/data/dev.csv'] and analysis_type='embeddings'"

Expected: Batch job for comprehensive analysis

## End-to-End Workflow Tests

### Prompt 18: Complete DNA Analysis Pipeline
"I want to analyze DNA sequences in examples/data/dev.csv:
1. First extract embeddings using extract_dna_embeddings
2. Then analyze similarity using analyze_sequence_similarity
3. Finally make predictions using predict_dna_sequences
4. Summarize all results"

Expected: Step-by-step execution with results from each tool

### Prompt 19: Memory-Aware Processing
"For the file examples/data/dev.csv:
1. First estimate memory requirements using extract_dna_embeddings_v2 with estimate_memory=true
2. If memory usage < 2GB, use extract_dna_embeddings_v2 directly
3. Otherwise, use submit_dna_embeddings_v2 for background processing"

Expected: Conditional processing based on memory estimate

### Prompt 20: Error Recovery Scenario
"Submit a DNA embeddings extraction job for examples/data/dev.csv. If it fails, show me the error log and suggest what might be wrong."

Expected: Job submission, status checking, error diagnosis if needed

## Planned Features Tests (Should Return Graceful Responses)

### Prompt 21: DNA Generation (Planned)
"Generate DNA sequences using generate_dna_sequences with prompts=['promoter sequence', 'coding sequence']"

Expected: Status "planned" with descriptive message

### Prompt 22: Variant Effect Prediction (Planned)
"Predict variant effects using predict_variant_effects with a mock variants file"

Expected: Status "planned" with descriptive message

### Prompt 23: Sequence Scoring (Planned)
"Score DNA sequences using score_sequences with examples/data/dev.csv"

Expected: Status "planned" with descriptive message

## Performance and Stress Tests

### Prompt 24: Large File Handling
"What happens when I try to extract embeddings from a file with 10,000 sequences? Should I use the sync or submit API?"

Expected: Guidance on choosing appropriate API

### Prompt 25: Concurrent Jobs
"Submit 3 different jobs in parallel and monitor their progress"

Expected: Multiple jobs running independently

## Integration Tests

### Prompt 26: Tool Chaining
"Create a pipeline that:
1. Extracts embeddings from examples/data/dev.csv
2. Uses those embeddings for similarity analysis
3. Clusters similar sequences
4. Saves all results to output/"

Expected: Successful chaining of multiple tools

### Prompt 27: Parameter Validation
"Test each tool with edge case parameters (empty strings, very large numbers, special characters)"

Expected: Graceful handling of invalid inputs

## Success Criteria

✅ **Tool Discovery**: All tools listed with accurate descriptions
✅ **Sync Tools**: Execute within 60 seconds, return structured results
✅ **Submit API**: Full workflow (submit → status → result → log) works
✅ **Error Handling**: Clear, helpful error messages for invalid inputs
✅ **Job Management**: Can list, cancel, and retrieve logs for jobs
✅ **Batch Processing**: Multiple files/inputs handled correctly
✅ **End-to-End**: Complex workflows execute successfully
✅ **Performance**: Appropriate tool selection based on data size
✅ **Documentation**: All features well-documented and discoverable

## Test Data Requirements

- `examples/data/dev.csv`: Small dataset (~100 sequences) for quick tests
- `examples/data/test.csv`: Additional test sequences
- `examples/data/train.csv`: Training data for classification tests
- Valid DNA sequences with proper format (sequence, label columns)
- File paths that exist and are accessible

## Expected Tool Count: 24+ Tools

1. get_job_status
2. get_job_result
3. get_job_log
4. cancel_job
5. list_jobs
6. generate_dna_sequences (planned)
7. predict_variant_effects (planned)
8. score_sequences (planned)
9. extract_dna_embeddings ⭐ (main working tool)
10. extract_dna_embeddings_v2 ⭐ (enhanced version)
11. analyze_sequence_similarity ⭐
12. predict_dna_sequences ⭐
13. classify_dna_sequences ⭐
14. submit_dna_classification
15. submit_sequence_similarity
16. submit_dna_prediction
17. submit_dna_generation (planned)
18. submit_variant_effect_prediction (planned)
19. submit_sequence_embeddings
20. submit_sequence_scoring (planned)
21. submit_dna_embeddings
22. submit_dna_embeddings_v2
23. submit_phage_genome_design (planned)
24. submit_batch_dna_generation (planned)
25. submit_batch_sequence_analysis
26. submit_batch_dna_embeddings

Note: ⭐ indicates fully functional tools, others may be planned or partial implementations.