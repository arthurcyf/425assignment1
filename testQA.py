import os, sys, csv, math, argparse, traceback
from nltk.tokenize import word_tokenize
from DocumentRetrievalModel import DocumentRetrievalModel
from ProcessedQuestion import ProcessedQuestion
from StanfordDataset import StanfordDataset

# ensure sibling imports work even if launched elsewhere
sys.path.append(os.path.dirname(__file__))

def computeAccuracy(topic, sd=None, bm25_k=1.2, bm25_b=0.75):
    """
    Returns a dict:
      {"Topic": str, "No of Ques": int, "Correct Retrieval": int, "OverallAccuracy": float(%)}
    Never returns None (on error returns zeros and logs the stack trace).
    """
    try:
        sd = sd or StanfordDataset()
        testPara = sd.getParagraph(topic)
        # removeStopWord=True, useStemmer=True (as per starter), plus BM25 params
        drm = DocumentRetrievalModel(testPara, True, True, bm25_k=bm25_k, bm25_b=bm25_b)

        result = []
        res = [[0,0],[0,0],[0,0],[0,0]]  # PERSON, DATE, LOCATION, OTHER
        devData = sd.getTopic(topic)

        # iterate paragraphs and questions
        for index in range(0, len(devData['paragraphs'])):
            p = devData['paragraphs'][index]
            for qNo in range(0, len(p['qas'])):
                pq = ProcessedQuestion(p['qas'][qNo]['question'], True, False, True)

                # map answer type bucket
                if pq.aType == 'PERSON':
                    bucket = 0
                elif pq.aType == 'DATE':
                    bucket = 1
                elif pq.aType == 'LOCATION':
                    bucket = 2
                else:
                    bucket = 3

                res[bucket][0] += 1
                r = drm.query(pq)  # predicted answer (string)

                answers = [ans['text'].lower() for ans in p['qas'][qNo]['answers']]
                r_low = r.lower()
                isMatch = False
                for rt in word_tokenize(r_low):
                    if any(rt in word_tokenize(ans) for ans in answers):
                        isMatch = True
                        res[bucket][1] += 1
                        break

                result.append((bucket, qNo, pq.question, r_low, str(answers), isMatch))

        noOfResult = len(result)
        correct = sum(1 for _,_,_,_,_,ok in result if ok)
        accuracy = -1 if noOfResult == 0 else correct / noOfResult

        return {
            "Topic": topic,
            "No of Ques": noOfResult,
            "Correct Retrieval": correct,
            "OverallAccuracy": round(accuracy * 100, 2)
        }

    except Exception as e:
        print(f"[computeAccuracy:{topic}] ERROR: {e}")
        traceback.print_exc()
        # safe fallback so caller doesn't crash
        return {
            "Topic": topic,
            "No of Ques": 0,
            "Correct Retrieval": 0,
            "OverallAccuracy": 0.0
        }

def runAll(bm25_k=1.2, bm25_b=0.75):
    sd = StanfordDataset()
    toCSV = []
    total = len(sd.titles)
    tA = 0.0
    seen = 0

    for i, title in enumerate(sd.titles, start=1):
        print(f'Testing all questions for "{title}"')
        d = computeAccuracy(title, sd=sd, bm25_k=bm25_k, bm25_b=bm25_b)
        # skip topics with no questions or if an error happened
        if not d or d.get("No of Ques", 0) == 0:
            continue
        toCSV.append(d)
        tA += d['OverallAccuracy']
        seen += 1
        print(f'{i}/{total}: {d["OverallAccuracy"]} / {round(tA/seen, 2)}')

    if not toCSV:
        print("No results produced (check dataset paths and NLTK data).")
        return

    print("OverallAccuracy : ", round(tA/seen, 2))
    keys = toCSV[0].keys()
    outname = f'accuracy_k{bm25_k}_b{bm25_b}.csv'
    with open(outname, 'w', newline='', encoding='utf-8') as output_file:
        dict_writer = csv.DictWriter(output_file, keys)
        dict_writer.writeheader()
        dict_writer.writerows(toCSV)
    print(f"Written the accuracy measure in {outname}. Done")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=float, default=1.2)
    ap.add_argument("--b", type=float, default=0.75)
    args = ap.parse_args()
    runAll(bm25_k=args.k, bm25_b=args.b)