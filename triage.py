"""Original, dependency-free synthetic ticket triage experiment."""
import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())

class Tfidf:
    def fit(self, texts):
        counts = Counter(word for text in texts for word in set(tokenize(text)))
        self.words = sorted(word for word, count in counts.items() if count >= 2)
        self.idf = [math.log((1 + len(texts)) / (1 + counts[w])) + 1 for w in self.words]
        return self

    def transform(self, texts):
        rows = []
        for text in texts:
            counts = Counter(tokenize(text))
            row = [counts[word] * idf for word, idf in zip(self.words, self.idf)]
            norm = math.sqrt(sum(x*x for x in row)) or 1
            rows.append([x/norm for x in row])
        return rows

def sigmoid(z):
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    exp = math.exp(z)
    return exp / (1 + exp)

def dot(a, b):
    return sum(x*y for x, y in zip(a, b))

def objective_gradient(X, y, w, b, penalty=.01):
    loss = 0.
    dw, db = [0.] * len(w), 0.
    for row, label in zip(X, y):
        z = dot(row, w) + b
        loss += max(z, 0) - label*z + math.log1p(math.exp(-abs(z)))
        residual = sigmoid(z) - label
        db += residual
        for i, x in enumerate(row):
            dw[i] += residual*x
    n = len(y)
    return (loss/n + penalty*dot(w,w)/2,
            [g/n + penalty*v for g,v in zip(dw,w)], db/n)

def fit(X, y, epochs=300, rate=1., penalty=.01):
    w, b = [0.] * len(X[0]), 0.
    losses = []
    for _ in range(epochs):
        loss, dw, db = objective_gradient(X,y,w,b,penalty)
        losses.append(loss)
        w = [v-rate*g for v,g in zip(w,dw)]
        b -= rate*db
    return w,b,losses

def predict(X,w,b):
    return [sigmoid(dot(x,w)+b) for x in X]

# Phrase pools deliberately overlap between urgency levels. Templates and
# examples are generated from scratch; no company/customer records.
REASONS = {
    1: ["checkout unavailable", "payment duplicated", "account locked", "service outage",
        "cannot submit order", "payment failed repeatedly", "production service slow"],
    0: ["change delivery address", "download invoice", "update account profile", "product question",
        "delivery status", "request refund status", "checkout feature suggestion"]
}
RARE = ["thanks for checking", "need an update", "please review", "following up", "any assistance"]
CONTEXT = ["mobile app", "desktop site", "storefront", "customer portal", "web dashboard"]
OPENERS = [
    ["hello I have", "please help with", "customer reports"],
    ["support request about", "could you check", "I noticed"],
    ["quick question regarding", "ticket concerns", "would like help with"]
]

def dataset(seed=19, n=180):
    rng = random.Random(seed)
    seen = set()
    groups = []
    for split, size in enumerate((n, n//3, n//3)):
        rows = []
        while len(rows) < size:
            label = int(rng.random() < .36)
            reason = rng.choice(REASONS[label])
            # 15% contradictory reason introduces irreducible label noise.
            if rng.random() < .15:
                reason = rng.choice(REASONS[1-label])
            text = f"{rng.choice(OPENERS[split])} {reason} on {rng.choice(CONTEXT)} {rng.choice(RARE)}"
            if text in seen:
                continue
            seen.add(text)
            rows.append((text,label))
        groups.append(rows)
    return groups

def metrics(y, p, threshold=.5):
    flags = [int(v >= threshold) for v in p]
    tp = sum(a==b==1 for a,b in zip(y,flags))
    tn = sum(a==b==0 for a,b in zip(y,flags))
    fp = sum(a==0 and b==1 for a,b in zip(y,flags))
    fn = sum(a==1 and b==0 for a,b in zip(y,flags))
    precision = tp/(tp+fp) if tp+fp else 0
    recall = tp/(tp+fn) if tp+fn else 0
    clipped = [min(1-1e-15,max(1e-15,v)) for v in p]
    return dict(accuracy=(tp+tn)/len(y), precision=precision, recall=recall,
                f1=2*precision*recall/(precision+recall) if precision+recall else 0,
                log_loss=-sum(a*math.log(b)+(1-a)*math.log1p(-b) for a,b in zip(y,clipped))/len(y),
                tp=tp,tn=tn,fp=fp,fn=fn)

def experiment(seed=19):
    train,val,test=dataset(seed)
    vectorizer=Tfidf().fit([text for text,_ in train])
    X,y=vectorizer.transform([text for text,_ in train]),[label for _,label in train]
    w,b,losses=fit(X,y)
    vp=predict(vectorizer.transform([t for t,_ in val]),w,b)
    vy=[l for _,l in val]
    # A missed urgent ticket costs 4 units, a false alert costs 1.
    def cost(threshold):
        m=metrics(vy,vp,threshold)
        return 4*m["fn"]+m["fp"]
    candidates=[i/20 for i in range(1,20)]
    threshold=min(candidates,key=lambda t:(cost(t),abs(t-.5)))
    ty=[l for _,l in test]
    tp=predict(vectorizer.transform([t for t,_ in test]),w,b)
    prevalence=sum(y)/len(y)
    report={"seed":seed,"split_sizes":list(map(len,(train,val,test))),
            "training_prevalence":prevalence,"training_loss_start":losses[0],
            "training_loss_end":losses[-1],"validation_threshold":threshold,
            "test_baseline":metrics(ty,[prevalence]*len(ty)),
            "test_default":metrics(ty,tp),"test_tuned":metrics(ty,tp,threshold),
            "highest_weights":sorted(zip(vectorizer.words,w),key=lambda x:x[1],reverse=True)[:5],
            "lowest_weights":sorted(zip(vectorizer.words,w),key=lambda x:x[1])[:5]}
    return report,vectorizer,w,b,threshold

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=19)
    parser.add_argument("--predict",help="Score an original fictional support ticket")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    report,vec,w,b,t=experiment(args.seed)
    if args.predict:
        p=predict(vec.transform([args.predict]),w,b)[0]
        report={"text":args.predict,"probability_score":p,"threshold":t,"urgent":p>=t}
    text=json.dumps(report,indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(text+"\n")
    print(text)
if __name__=="__main__":
    main()
