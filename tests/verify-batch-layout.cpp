// Host-only contract between the proposer, verifier and independent commits.
#include "verify_batch.h"
#include <algorithm>
#include <cassert>
#include <vector>

int main() {
    using g9::VerifyBatch;
    const int32_t drafts[2][3] = {{201,202,203},{401,402,403}};
    int cases = 0;
    for (int reverse : {0,1}) for (int da : {1,2,3}) for (int db : {1,2,3}) {
        const int depth[] = {da,db};
        VerifyBatch b;
        for (int s : {reverse,1-reverse}) b.add(s, 50+s, drafts[s], depth[s]);
        assert(b.rows == da+db+2);
        for (int a = 0; a <= da; ++a) for (int c = 0; c <= db; ++c) {
            const int accepted[] = {a,c};
            int keep[2];
            for (int i = 0; i < 2; ++i) {
                auto l = b.lanes[i];
                int s = l.slot;
                keep[i] = 1 + accepted[s];
                for (int j = 0; j < l.width; ++j) {
                    assert(b.slots[l.first+j] == s && b.offsets[l.first+j] == j);
                    assert(b.tokens[l.first+j] == (j ? drafts[s][j-1] : 50+s));
                }
                std::vector<int32_t> committed(b.tokens.begin()+l.first,b.tokens.begin()+l.first+keep[i]);
                assert(committed.front() == 50+s && (int)committed.size() == 1+accepted[s]);
                assert(std::equal(committed.begin()+1,committed.end(),drafts[s]));
            }
            b.check_commits(keep);
            ++cases;
        }
        for (int i = 0; i < 2; ++i) {
            int keep[] = {1,1}; keep[i] = b.lanes[i].width + 1;
            try { b.check_commits(keep); return 1; } catch (const std::invalid_argument &) {}
        }
        try { b.add(0, 0, drafts[0], 1); return 1; } catch (const std::invalid_argument &) {}
    }
    assert(cases == 162);
}
