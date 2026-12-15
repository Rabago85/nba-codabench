def exchanges(defenders,before,after):
    """Canonical signature for each connected exchange of primary assignments."""
    before=list(map(int,before));after=list(map(int,after));defenders=list(map(int,defenders))
    owner={o:i for i,o in enumerate(before)};remaining={i for i in range(len(before))if before[i]!=after[i]};result=[]
    while remaining:
        first=min(remaining);cycle=[];i=first
        while i in remaining:
            remaining.remove(i);cycle.append([defenders[i],before[i],after[i]]);i=owner[after[i]]
        result.append(sorted(cycle))
    return result

