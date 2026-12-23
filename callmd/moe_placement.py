"""Capacity-constrained expert co-location and redundant placement.

Costs are counts of actual routed destinations. No token or expert is pruned.
"""
import collections
import itertools
import math


def affinity(rows,n):
    hits = [0]*n
    matrix = [[0.]*n for _ in hits]
    for row in rows:
        for i,g in row:
            hits[i] += 1
            matrix[i][i] += g
        for (i,g),(j,h) in itertools.combinations(row,2):
            matrix[i][j] += g*h
            matrix[j][i] += g*h
    return hits,matrix


def route(copies,options,load):
    """Cover the most remaining experts, then prefer the least busy destination."""
    chosen = {}
    while options:
        node = min({p for e in options for p in copies[e]},
                   key=lambda p:(-sum(p in copies[e] for e in options),load[p],p))
        for e in list(options):
            if node in copies[e]:
                chosen[e] = node
                load[node] += 1
                options.remove(e)
    return chosen


def traffic(layout,trace,width,expert_bytes,nodes):
    slots = [0]*nodes
    load = [0]*nodes
    transfers = [0]*nodes
    batches = 0
    assignment = []
    for layer,rows in zip(layout,trace,strict=True):
        for copies in layer:
            for p in copies:
                slots[p] += 1
        paths = []
        used = set()
        # Each layer is an independent prefill batch, as in the live dispatcher.
        current = [0]*nodes
        for row in rows:
            selected = route(layer,[e for e,_ in row],current)
            paths.append([selected[e] for e,_ in row])
            for p in set(selected.values()):
                transfers[p] += 1
                used.add(p)
        assignment.append(paths)
        load = [a+b for a,b in zip(load,current)]
        batches += len(used)
    return dict(slots=slots,load=load,visits=transfers,paths=assignment,
                peak_bytes=max(slots)*expert_bytes,total_bytes=sum(slots)*expert_bytes,
                tensor_bytes=sum(transfers)*2*width*4,vectors=sum(transfers)*2,
                messages=batches*2)


def sequential_layout(stages,n,nodes,capacity):
    """Respect heterogeneous capacities while preferring contiguous groups."""
    if capacity is None:
        capacity = [stages*n]*nodes
    if (len(capacity)!=nodes or any(type(v)!=int or v<=0 for v in capacity)
            or sum(capacity)<stages*n):
        raise ValueError(f"Each computer needs a slot and the model needs {stages*n} slots in total")
    slots = [0]*nodes
    layout = []
    for l in range(stages):
        layer = []
        for i in range(n):
            p = (i*nodes//n+l)%nodes
            if slots[p]>=capacity[p]:
                p = min((j for j in range(nodes) if slots[j]<capacity[j]),
                        key=lambda j:(slots[j],j))
            layer.append([p])
            slots[p] += 1
        layout.append(layer)
    return layout,slots


def restore_layout(saved,stages,n,nodes,replicas,capacity):
    """Reject identity drift upstream, then validate every assignment again."""
    total = 0
    slots = [0]*nodes
    if not isinstance(saved,list) or len(saved)!=stages:
        raise ValueError("Map layer count mismatch")
    for layer in saved:
        if not isinstance(layer,list) or len(layer)!=n:
            raise ValueError("Map expert count mismatch")
        for copies in layer:
            if (not isinstance(copies,list) or not 1<=len(copies)<=nodes or
                    any(type(v)!=int or not 0<=v<nodes for v in copies)
                    or len(set(copies))!=len(copies)):
                raise ValueError("Invalid expert owner or replica")
            total += len(copies)
            for v in copies:
                slots[v] += 1
    if (total>stages*n+replicas or min(slots)==0 or
            (capacity is not None and any(used>cap for used,cap in zip(slots,capacity)))):
        raise ValueError("Saved map violates current replica, client or memory limits")
    return saved


def place(trace,n,nodes,replicas,capacity=None,check=lambda:None,load_factor=1.5):
    """Balanced sequential seed, paired exchanges, then best marginal replica.

    Keep the number of primary slots on each client fixed. Charge a penalty of
    one round trip per four additional calls on the busiest client. An exchange
    may never increase the number of destinations relative to the previous step.
    """
    if not 2<=nodes<=min(8,n) or not 0<=replicas<=min(64,n*len(trace)*(nodes-1)):
        raise ValueError("Check computer count and replica budget")
    stages = len(trace)
    layout,slots = sequential_layout(stages,n,nodes,capacity)
    if capacity is None:
        capacity = [max(slots)+replicas]*nodes
    sequential = [[a[:] for a in layer] for layer in layout]
    observations = []
    ceilings = []
    def cost(layer,l):
        calls = [0]*nodes
        visits = 0
        for options in observations[l]:
            assignments = route(layer,list(options),calls)
            visits += len(set(assignments.values()))
        if l<len(ceilings) and max(calls)>ceilings[l]:
            return math.inf,visits,max(calls)
        return 4*visits+max(calls),visits,max(calls)
    scores = []
    for l,rows in enumerate(trace):
        observations.append([[e for e,_ in r] for r in rows])
        layer = layout[l]
        _,matrix = affinity(rows,n)
        active = {e for opts in observations[l] for e in opts}
        def gain(pair):
            i,j = pair
            return sum((matrix[i][k]-matrix[j][k])*((layer[k]==layer[j])-(layer[k]==layer[i]))
                       for k in active if k!=i and k!=j)
        score = cost(layer,l)
        ideal = sum(map(len,rows))/nodes
        ceilings.append(max(score[2],math.ceil(ideal*load_factor)))
        for _ in range(min(6,n)):
            check()
            swaps = ((i,j) for i,j in itertools.combinations(range(n),2)
                     if (i in active or j in active) and layer[i]!=layer[j])
            best,move = score,None
            for i,j in sorted(swaps,key=gain,reverse=True)[:48]:
                layer[i],layer[j] = layer[j],layer[i]
                trial = cost(layer,l)
                layer[i],layer[j] = layer[j],layer[i]
                if trial<best and trial[1]<=score[1]:
                    best,move = trial,(i,j)
            if not move:
                break
            i,j = move
            layer[i],layer[j] = layer[j],layer[i]
            score = best
        scores.append(score)
    # Rank proposals with co-routing demand and evaluate actual destination counts.
    # Cache per-layer improvements until a capacity or that layer's map changes.
    def proposals(l):
        check()
        layer = layout[l]
        demand = collections.Counter((e,p) for row in observations[l] for e in row
                                     for other in row if other!=e for p in layer[other]
                                     if p not in layer[e] and slots[p]<capacity[p])
        for (e,p),_ in demand.most_common(48):
            layer[e].append(p)
            trial = cost(layer,l)
            layer[e].pop()
            gain = scores[l][0]-trial[0]
            if gain>0 and trial[1]<=scores[l][1]:
                yield (gain,scores[l][1]-trial[1],l,e,p,trial)
    candidates = [list(proposals(l)) for l in range(stages)] if replicas else []
    for _ in range(replicas):
        best = max((x for items in candidates for x in items if slots[x[4]]<capacity[x[4]]),default=None)
        if not best:
            break
        _,_,l,e,p,score = best
        layout[l][e].append(p)
        slots[p] += 1
        scores[l] = score
        candidates[l] = list(proposals(l))
    return sequential,layout
