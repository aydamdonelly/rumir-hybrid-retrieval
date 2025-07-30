#!/usr/bin/env python3
"""
Temporary script to fix the remaining token extraction code in dual_retrievers.py
"""

def fix_dual_retrievers():
    file_path = "src/retrieval/dual_retrievers.py"
    
    # Read the file
    with open(file_path, 'r') as f:
        content = f.read()
    
    # Pattern to replace (appears in lines around 622-623 and 884-885)
    old_pattern = """                    # Clean token by removing SentencePiece prefix
                    clean_token = token.lstrip('▁')
                    
                    # Filter tokens
                    if (len(clean_token) > 1 and  # Skip single characters
                        not token.startswith('[') and  # Skip special tokens
                        clean_token.lower() not in query.lower() and  # Skip tokens already in query
                        clean_token.lower() not in STOPWORDS and  # Skip stopwords
                        importance > 0.1):  # Importance threshold
                        
                        weighted_score = importance * doc_weight
                        if clean_token in global_token_scores:
                            global_token_scores[clean_token] += weighted_score
                        else:
                            global_token_scores[clean_token] = weighted_score"""
    
    new_pattern = """                    # Token is already cleaned and lowercased by merge_subwords
                    # Filter tokens
                    if (len(token) > 1 and  # Skip single characters
                        not token.startswith('[') and  # Skip special tokens
                        token.lower() not in query.lower() and  # Skip tokens already in query
                        token.lower() not in STOPWORDS and  # Skip stopwords
                        importance > 0.1):  # Importance threshold
                        
                        weighted_score = importance * doc_weight
                        if token in global_token_scores:
                            global_token_scores[token] += weighted_score
                        else:
                            global_token_scores[token] = weighted_score"""
    
    # Replace all occurrences
    updated_content = content.replace(old_pattern, new_pattern)
    
    # Write back to file
    with open(file_path, 'w') as f:
        f.write(updated_content)
    
    print(f"Fixed {file_path}")
    print(f"Replacements made: {content.count(old_pattern)}")

if __name__ == "__main__":
    fix_dual_retrievers() 