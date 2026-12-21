from core import retrieve, build_messages

def test_retrieval():
    chunks = [{'page':1,'text':'cats'}, {'page':2,'text':'dogs'}]
    hits = retrieve(chunks, [[1,0],[0,1]], [0,1], k=1)
    assert hits[0]['page'] == 2

def test_citation_prompt():
    assert '[Page 3]' in build_messages('q',[{'page':3,'text':'evidence'}])[1]['content']

def test_empty():
    assert retrieve([], [], [1]) == []
