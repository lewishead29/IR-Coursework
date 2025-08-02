#------------------------------------------------------------------------------------------
# Program name: utils.py
# Description:  Program to hold utility functions for the information retrieval system
#
# Author:       Lewis Head
# Date:         12/01/2023
# Version:      3.0
#------------------------------------------------------------------------------------------

# Import neccessary modules
from bs4 import BeautifulSoup
import os
from nltk.corpus import wordnet

# Method to assign the file name of the ranking output file
def get_next_filename():

  j = 1
  while True:
      rank_fname = f"ranking{j}.txt"
      if not os.path.exists(rank_fname):
          break
      j += 1

  return rank_fname

def expand_query(query):
    # Identify synonyms of each query term
    synonyms = []
    for word in query:
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                synonyms.append(lemma.name())
    # Remove duplicates and add synonyms to original query
    synonyms = list(set(synonyms))
    expanded_query = list(set(query + synonyms))

    return expanded_query

# Method to return term weighting depending on whether term is in title, header or body.
def get_tf_weighting(folder_path, doc_id, term):
    # Initialise the weighting factors
    weighting_title = 3
    weighting_hdr = 2
    weighting_body = 1

    # Initialise the counters
    count_title = 0
    count_hdr = 0
    count_body = 0

    full_path = os.path.join(folder_path, doc_id)

    with open(full_path, 'r') as f:
        html_doc = f.read()

    # Use BeautifulSoup to parse the file
    soup = BeautifulSoup(html_doc, 'html.parser')
    title = soup.title.string.lower()# Copy the title text into a variable
    count_title = title.count(term) # Count the number of occurences of the search term in the title
    
    headers = soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6']) # Find all header tags and copy them into a list
    for header in headers:
        count_hdr += header.text.lower().count(term) # Count the number of occurences of the search term in the headers
   
    body = soup.body.get_text().lower()
    count_body = body.count(term) # Count the number of occurences in the body

    # Calculate the weighting
    tf_weighting = (count_title * weighting_title) + (count_hdr * weighting_hdr) + (count_body * weighting_body)
    count_total = count_title + count_hdr + count_body
    if count_total > 0:
      tf_weighting = tf_weighting/count_total # Calculate the uplift factor
    else:
      tf_weighting = 1
    f.close()

    return tf_weighting # Return the weighting