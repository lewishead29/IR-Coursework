#------------------------------------------------------------------------------------------
# Program name: main.py
# Description:  Main program to run the information retrieval system
#
# Author:       Lewis Head
# Date:         14/01/2023
# Version:      6.0
#------------------------------------------------------------------------------------------

# Import Needed Libraries
import sys
import os
from os import listdir, path
import re
from collections import defaultdict
from math import log
import time
import datetime
from bs4 import BeautifulSoup
from json import dump
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from utils import get_next_filename, get_tf_weighting, expand_query

# Boolean variables to allow for customisation of program modifications
stopWordsEnabled = False
stemmingEnabled = False
lemmatisationEnabled = False
queryExpansionEnabled = False
weightingsEnabled = False
ranking_display_limit = True

# Method to clean the HTML of the provided file
def clean_html(html):
    soup = BeautifulSoup(html, "html.parser")

    for tag in ["script", "style", "noscript", "footer", "nav"]: # Remove script, style, and footer/nav tags
        for element in soup.find_all(tag):
            element.extract()
    
    text = soup.get_text() # Extract text from remaining tags
    text = re.sub("[0-9.?!,:;\-(){}'\"]|\\n", "", text) # Remove all punctuation, numbers, and newlines
    text = text.lower().strip() # Make everything lowercase and strip leading and trailing whitespace
    text = re.sub(r'\s+', ' ', text) # Replace consecutive whitespace with a single space
    text = text.replace('\\n', '') # remove new line symbol
    text = text.replace('—', '') # remove EM dash symbol
    words = text.split(' ') # Split the text into a list of words to be returned

    return words

# Method to create the corpus dictionary
def create_corpus(folder):
    corpus = {}
    # Iterate through all files in the provided folder
    for file in listdir(folder):
        file_path = path.join(folder, file)
        with open(file_path, "r", encoding="utf-8") as f:
            html = f.read()
            words = clean_html(html) # Clean the contents of the parsed file
            cleaned_words = []
            for word in words  : # Iterate through the remaining words in the document
                word = PorterStemmer().stem(word) if stemmingEnabled else word # Stem the word if stemming is enabled
                word = WordNetLemmatizer().lemmatize(word) if lemmatisationEnabled else word # Lemmatize the word if lemmatisation is enabled
                cleaned_words.append(word)
            doc_id = file
            corpus[doc_id] = cleaned_words # Add the cleaned file to the corpus
    return corpus # Return the corpus dictionary

# Method to create the inverted index/postings list
def create_inverted_index(corpus):
    inverted_index = defaultdict(dict)
    num_docs = len(corpus) # Get the number of documents in the corpus

    stopwords_set = set(stopwords.words("english")) if stopWordsEnabled else set() # Create a set of stop words if stop words are enabled, otherwise create an empty set
    
    for doc_id, words in corpus.items(): # Iterate through each document in the corpus
        doc_magnitude = len(words) ** 0.5 # Calculate the magnitude of the document vector

        doc_words = set(words)
        doc_words -= stopwords_set # Remove the stop words from the list of words in the document

        for word in doc_words: # Iterate through the remaining words in the document
            if word not in inverted_index:
                inverted_index[word] = {doc_id: 1 / doc_magnitude} # If the word is not in the inverted index, add it with the current document and the normalized magnitude
            else:
                inverted_index[word][doc_id] = inverted_index[word].get(doc_id, 0) + 1 / doc_magnitude # If the word is already in the inverted index, add the current document to the index for the word, and increment the magnitude

    for word, doc_vector in inverted_index.items(): # Iterate through each word in the inverted index
        idf = log(num_docs / len(doc_vector)) # Calculate the idf for the word
          
        for doc_id, tf in doc_vector.items(): # Calculate the tf*idf score for the word in each document

            if weightingsEnabled:
                tf_weighting = get_tf_weighting(folder_path,doc_id,word)
                doc_vector[doc_id] = tf * idf * tf_weighting
            else:
                doc_vector[doc_id] = tf * idf

    return inverted_index

# Method to create the docids dictionary
def create_docids(corpus):
    docids = {}
    # Iterate through each document in the corpus
    for i, (doc_id, words) in enumerate(corpus.items()): 
        docids[i] = doc_id # Add the document id to the docids dictionary
    return docids

# Method to allow user to submit a query and receive a ranked list
def query(query_string, corpus, inverted_index):
    start_time = time.time() # Start the timer
    query_words = clean_html(query_string) # Clean the query

    if stemmingEnabled:
        query_words = [PorterStemmer().stem(term) for term in query_words] # Stem the query if stemming is enabled
    else:
        if lemmatisationEnabled:
           query_words = [WordNetLemmatizer().lemmatize(term) for term in query_words] # Lemmatize the query if lemmatisation is enabled

    query_words = expand_query(query_words) if queryExpansionEnabled else query_words # Expand the query if query expansion is enabled
    doc_ids = []
    for word in query_words:
        if word in inverted_index:
            doc_ids.extend(inverted_index[word])
        
    doc_ids = set(doc_ids)
    scores = defaultdict(float)
    for doc_id in doc_ids:
        score = 0
        doc_vector = defaultdict(int)
        
        for word in corpus[doc_id]:
            doc_vector[word] += 1
            query_vector = defaultdict(int)
        for word in query_words:
            query_vector[word] += 1
        # Normalize the query vectors
        query_magnitude = 0
        for word, count in query_vector.items():
            query_magnitude += count ** 2
        query_magnitude = query_magnitude ** 0.5

        for word, count in query_vector.items():
            query_vector[word] /= query_magnitude
        doc_magnitude = 0

        # Normalize the document vectors
        for word, count in doc_vector.items():
            doc_magnitude += count ** 2
        doc_magnitude = doc_magnitude ** 0.5
        
        for word, count in doc_vector.items():
            doc_vector[word] /= doc_magnitude
        
        # Calculate the dot product of the query and document vectors
        dot_product = 0
        for word in query_vector:
            if word in doc_vector:
                dot_product += query_vector[word] * doc_vector[word]
        # Scale the scores by the cosine similarity between the query and document vectors
        similarity = dot_product
        # Add the tf*idf scores from the inverted index to the total score for the document
        for query_word in query_words:
            if query_word in inverted_index and doc_id in inverted_index[query_word]:
                score += inverted_index[query_word][doc_id] * similarity
        scores[doc_id] = score
    
    # Sort the scores in descending order and print the top 10 results
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    scores_over_zero = [score for doc_id, score in sorted_scores if score > 0]
    end_time = time.time()
    query_time = end_time - start_time


    #sorted_scores_filtered = [(doc_id, score) for doc_id, score in sorted_scores if score > 0]
    if ranking_display_limit:
        sorted_scores_filtered = sorted_scores_filtered[:10]

    rank_fname = get_next_filename()

    with open(rank_fname, "a") as f:
        f.write(f"Query: {query_string}\n\n")
    for i, (doc_id, score) in enumerate(sorted_scores_filtered):
        with open(rank_fname, "a") as f:
            f.write(f"Ranking: {i+1} || URL: {doc_id} || Score: {score} \n")
        print(f"Ranking: {i+1} || URL: {doc_id} || Score: {score}")

    with open(rank_fname, "a") as f:
        f.write(f"\n{len(scores_over_zero)} results found in {query_time} seconds")
    f.close()
    
    print("\n---------------------------------------------------------------------\n")
    print(len(scores_over_zero), "results found in", query_time, "seconds, for query: '{}'".format(query_string))
    print("\n---------------------------------------------------------------------\n")

# Get command line arguments
if len(sys.argv) == 1:
    print("Please provide a directory to process")
    exit(1)

folder_path = sys.argv[1]

if (not path.exists(folder_path)):
    print("Please provide a valid directory to process")
    exit(1)

if (len(listdir(folder_path)) < 1):
    print("Please provide a directory with files to process")
    exit(1)


# Create the corpus, postings, and docids dictionaries
startTime = time.time()
os.system('cls') # clear screen
current_time = datetime.datetime.now()
corpus = create_corpus(folder_path)
postings = create_inverted_index(corpus)
docids = create_docids(corpus)
endTime = time.time()
print("Total time to build corpus/postings list:", endTime-startTime)
with open('corpus.json', 'w') as f:
    dump(corpus, f)
with open('postings.json', 'w') as f:
    dump(postings, f)
print("Length of inverted index:", len(postings))
with open('docids.json', 'w') as f:
    dump(docids, f)


while True:
    usr_query = input("\nEnter a query: ")
    os.system('cls')
    if usr_query == "exit": break
    print(query(usr_query, corpus, postings))