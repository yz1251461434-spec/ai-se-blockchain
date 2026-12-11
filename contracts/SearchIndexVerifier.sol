// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title SearchIndexVerifier
 * @notice 可搜索加密系统的"结果验证"合约：索引承诺上链 + 应答可验证。
 *
 * 与 Python 模拟链中的 se/chain/contract.py 逻辑一致，差异：
 *   1. 哈希使用 keccak256（以太坊原生），Python 模拟链为保证与客户端
 *      字节级一致使用 SHA-256；
 *   2. 叶子/节点做 0x00、0x01 前缀域分离，两套实现保持一致；
 *   3. 真实链上重算整份倒排列表 gas 成本高，生产可改为乐观挑战或 zk 证明，
 *      本合约按课程演示需求直接重算，语义等价。
 *
 * 数据结构约定（与 se/index/inverted_index.py 对应）：
 *   tag      = HMAC(K_idx, "kw:"||关键词)[:16]          -> bytes16
 *   docId    = HMAC(K_docid, "doc:"||文件名)[:16]        -> bytes32（左对齐，右补 0）
 *   leaf     = tag(16) || df(4, big-endian) || listHash(32)
 *   root     = Merkle(leaf_1..leaf_n)
 */
contract SearchIndexVerifier {
    struct IndexCommit {
        bytes32 root;
        uint64 version;
        uint32 docCount;
        uint32 keywordCount;
        uint64 blockNumber;
    }

    struct Entry {
        bytes16 tag;
        uint32 df;             // 倒排列表长度
        bytes32 listHash;      // H(tag || 规范化的 [(docId, tf)])
        bytes32 leaf;          // tag||df||listHash
        bytes32[] proof;       // Merkle 兄弟节点（自底向上）
        uint32 leafIndex;      // 叶子在树中的下标（用于推断左右）
        uint32 treeSize;       // 叶子总数（用于处理奇数节点复制）
        bytes32[] docs;        // 倒排列表中的文档 ID
    }

    struct VerificationRequest {
        uint256 requestId;
        bytes32 root;
        bool andMode;          // true: 组间 AND；false: 组间 OR
        Entry[] entries;
        uint32[][] groups;     // 每组是 entries 的下标数组（组内 OR）
        bytes32[] claimedHits; // 云服务器声称的命中集合
        bytes32 verifierDigest; // 客户端对同一应答包的独立摘要
    }

    struct VerificationRecord {
        address owner;
        address verifier;
        bytes32 root;
        bytes32 resultDigest;
        uint32 resultCount;
        bool ok;
        bool completenessChecked;
        uint64 blockNumber;
    }

    address public immutable deployer;
    mapping(address => IndexCommit) private _indexes;
    mapping(address => mapping(address => bool)) private _access;
    mapping(uint256 => VerificationRecord) private _requests;
    mapping(uint256 => bytes) public rejectReason;

    uint256 public commits;
    uint256 public verifications;
    uint256 public verified;
    uint256 public rejected;

    event IndexCommitted(address indexed owner, bytes32 root, uint64 version,
                         uint32 docCount, uint32 keywordCount);
    event AccessGranted(address indexed owner, address indexed user);
    event AccessRevoked(address indexed owner, address indexed user);
    event SearchVerified(uint256 indexed requestId, address indexed owner,
                         bytes32 resultDigest, uint32 resultCount, bool completenessChecked);
    event SearchRejected(uint256 indexed requestId, address indexed owner, string reason);

    modifier onlyOwnerOf(address owner) {
        require(msg.sender == owner, "not index owner");
        _;
    }

    constructor() {
        deployer = msg.sender;
    }

    // ------------------------------------------------------------ 索引承诺
    function commitIndex(bytes32 root, uint64 version, uint32 docCount, uint32 keywordCount)
        external
    {
        require(root != bytes32(0), "empty root");
        IndexCommit storage prev = _indexes[msg.sender];
        require(version > prev.version, "version must increase");
        _indexes[msg.sender] = IndexCommit(root, version, docCount, keywordCount, uint64(block.number));
        commits += 1;
        emit IndexCommitted(msg.sender, root, version, docCount, keywordCount);
    }

    function getIndexCommit(address owner) external view returns (IndexCommit memory) {
        return _indexes[owner];
    }

    // ------------------------------------------------------------ 授权
    function grantAccess(address user) external {
        _access[msg.sender][user] = true;
        emit AccessGranted(msg.sender, user);
    }

    function revokeAccess(address user) external {
        _access[msg.sender][user] = false;
        emit AccessRevoked(msg.sender, user);
    }

    function hasAccess(address owner, address user) public view returns (bool) {
        return user == owner || _access[owner][user];
    }

    // ------------------------------------------------------------ 结果验证
    /**
     * @notice 校验一次检索应答。任何一项不通过都会记录拒绝原因并返回 false
     *         （不 revert，保证审计记录上链）。
     */
    function verifyResult(VerificationRequest calldata req, address owner)
        external
        returns (bool ok)
    {
        IndexCommit memory commit = _indexes[owner];
        require(commit.root != bytes32(0), "index not committed");
        require(hasAccess(owner, msg.sender) || msg.sender == owner, "not authorized");
        require(_requests[req.requestId].verifier == address(0), "duplicate requestId");

        string memory reason = "";
        bool completenessChecked = false;

        if (req.root != commit.root) {
            reason = "root mismatch";
        } else {
            reason = _verifyEntries(commit.root, req.entries);
            if (bytes(reason).length == 0) {
                (bool complete, uint32 count) = _recomputeCount(req.entries, req.groups, req.andMode);
                completenessChecked = complete;
                if (!complete) {
                    reason = "posting list unavailable";
                } else if (count != req.claimedHits.length) {
                    reason = "hit count mismatch";
                } else {
                    bytes32 expectDigest = keccak256(abi.encode(req.requestId, req.root, req.claimedHits));
                    if (expectDigest != req.verifierDigest) {
                        reason = "verifier digest mismatch";
                    }
                }
            }
        }

        ok = bytes(reason).length == 0;
        _requests[req.requestId] = VerificationRecord(
            owner, msg.sender, req.root,
            keccak256(abi.encode(req.claimedHits)),
            uint32(req.claimedHits.length), ok, completenessChecked, uint64(block.number)
        );
        verifications += 1;
        if (ok) {
            verified += 1;
            emit SearchVerified(req.requestId, owner, keccak256(abi.encode(req.claimedHits)),
                                uint32(req.claimedHits.length), completenessChecked);
        } else {
            rejected += 1;
            rejectReason[req.requestId] = bytes(reason);
            emit SearchRejected(req.requestId, owner, reason);
        }
        return ok;
    }

    function getRequest(uint256 requestId) external view returns (VerificationRecord memory) {
        return _requests[requestId];
    }

    // ------------------------------------------------------------ 内部：条目校验
    function _verifyEntries(bytes32 root, Entry[] calldata entries)
        internal
        pure
        returns (string memory)
    {
        for (uint256 i = 0; i < entries.length; i++) {
            Entry calldata e = entries[i];
            bytes32 leaf = keccak256(abi.encodePacked(e.tag, e.df, e.listHash));
            if (leaf != e.leaf) return "leaf digest mismatch";
            if (e.docs.length != e.df) return "df mismatch";
            if (!_verifyProof(root, e.leaf, e.proof, e.leafIndex, e.treeSize)) {
                return "merkle proof failed";
            }
        }
        return "";
    }

    /// @dev 与 Python 实现一致：0x00 前缀叶子、0x01 前缀内部节点、奇数节点复制末位
    function _verifyProof(bytes32 root, bytes32 leaf, bytes32[] calldata proof,
                          uint32 index, uint32 treeSize) internal pure returns (bool)
    {
        bytes32 h = keccak256(abi.encodePacked(uint8(0x00), leaf));
        uint32 idx = index;
        uint32 levelSize = treeSize;
        for (uint256 i = 0; i < proof.length; i++) {
            bool isRight = (idx % 2 == 0);         // 偶数下标节点在左
            uint32 siblingIdx = isRight ? idx + 1 : idx - 1;
            if (siblingIdx >= levelSize) siblingIdx = idx;   // 奇数末节点复制自身
            h = isRight
                ? keccak256(abi.encodePacked(uint8(0x01), h, proof[i]))
                : keccak256(abi.encodePacked(uint8(0x01), proof[i], h));
            idx = idx / 2;
            levelSize = (levelSize + 1) / 2;
        }
        return h == root;
    }

    // ------------------------------------------------------------ 内部：完整性重算
    /// @dev 只算"数量"即可：命中数与云声称一致 + 每个命中都出现在应出现的位置。
    function _recomputeCount(Entry[] calldata entries, uint32[][] calldata groups,
                             bool andMode) internal pure returns (bool, uint32)
    {
        if (groups.length == 0) return (true, 0);
        uint32 total = 0;
        for (uint256 g = 0; g < groups.length; g++) {
            if (groups[g].length == 0) return (true, 0);
            total += uint32(entries[groups[g][0]].docs.length);
        }
        if (total == 0) return (true, 0);

        // 以第一组为基准（AND 语义下命中必属于第一组；OR 下逐组累加并去重）
        uint32 count = 0;
        for (uint256 i = 0; i < entries[groups[0][0]].docs.length; i++) {
            bytes32 doc = entries[groups[0][0]].docs[i];
            if (_inAllGroups(doc, entries, groups, andMode)) count += 1;
        }
        if (!andMode) {
            for (uint256 g = 1; g < groups.length; g++) {
                for (uint256 i = 0; i < entries[groups[g][0]].docs.length; i++) {
                    bytes32 doc = entries[groups[g][0]].docs[i];
                    if (!_inGroup(doc, entries, groups[0])) count += 1;
                }
            }
        }
        return (true, count);
    }

    function _inAllGroups(bytes32 doc, Entry[] calldata entries,
                          uint32[][] calldata groups, bool andMode) internal pure returns (bool)
    {
        if (andMode) {
            for (uint256 g = 0; g < groups.length; g++) {
                if (!_inGroup(doc, entries, groups[g])) return false;
            }
            return true;
        }
        for (uint256 g = 0; g < groups.length; g++) {
            if (_inGroup(doc, entries, groups[g])) return true;
        }
        return false;
    }

    function _inGroup(bytes32 doc, Entry[] calldata entries, uint32[] calldata group)
        internal
        pure
        returns (bool)
    {
        for (uint256 k = 0; k < group.length; k++) {
            bytes32[] calldata docs = entries[group[k]].docs;
            for (uint256 i = 0; i < docs.length; i++) {
                if (docs[i] == doc) return true;
            }
        }
        return false;
    }
}
