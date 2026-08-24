// Independent order-0 byte-rANS tiles for the Round-29 exact-codec audit.
// The format is deliberately small and auditable, not a CUDA implementation.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr uint32_t SCALE_BITS = 12;
static constexpr uint32_t TOTAL = 1u << SCALE_BITS;
static constexpr uint32_t RANS_L = 1u << 23;
static constexpr uint32_t TILE = 1u << 20;
static constexpr char MAGIC[8] = {'E','A','R','A','N','S','2','9'};

template <class T> void write_value(std::ostream& out, T value) {
  out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}
template <class T> T read_value(std::istream& in) {
  T value{}; in.read(reinterpret_cast<char*>(&value), sizeof(value));
  if (!in) throw std::runtime_error("truncated rANS stream"); return value;
}

static std::array<uint16_t, 256> normalized(const std::vector<uint8_t>& data) {
  std::array<uint64_t, 256> count{};
  for (uint8_t value : data) ++count[value];
  std::array<uint16_t, 256> freq{};
  std::array<double, 256> remainder{};
  uint32_t used = 0;
  for (size_t i = 0; i < 256; ++i) {
    if (!count[i]) continue;
    double exact = double(count[i]) * TOTAL / data.size();
    freq[i] = std::max<uint16_t>(1, static_cast<uint16_t>(exact));
    remainder[i] = exact - static_cast<uint16_t>(exact);
    used += freq[i];
  }
  while (used < TOTAL) {
    size_t best = 0;
    for (size_t i = 1; i < 256; ++i) if (count[i] && remainder[i] > remainder[best]) best = i;
    ++freq[best]; remainder[best] = -1.0; ++used;
  }
  while (used > TOTAL) {
    size_t best = 0;
    for (size_t i = 1; i < 256; ++i)
      if (freq[i] > 1 && (freq[best] <= 1 || remainder[i] < remainder[best])) best = i;
    if (freq[best] <= 1) throw std::runtime_error("frequency normalization failed");
    --freq[best]; --used;
  }
  return freq;
}

static std::vector<uint8_t> encode_tile(const std::vector<uint8_t>& data,
                                        const std::array<uint16_t,256>& freq) {
  std::array<uint32_t,256> cum{}; uint32_t sum = 0;
  for (size_t i=0;i<256;++i) { cum[i]=sum; sum += freq[i]; }
  uint32_t state = RANS_L; std::vector<uint8_t> emitted; emitted.reserve(data.size());
  for (auto it=data.rbegin(); it!=data.rend(); ++it) {
    uint32_t f=freq[*it], c=cum[*it];
    uint32_t xmax=((RANS_L >> SCALE_BITS) << 8) * f;
    while (state >= xmax) { emitted.push_back(uint8_t(state)); state >>= 8; }
    state = (state / f << SCALE_BITS) + state % f + c;
  }
  std::vector<uint8_t> out; out.reserve(4 + emitted.size());
  for (int i=0;i<4;++i) out.push_back(uint8_t(state >> (8*i)));
  for (auto it=emitted.rbegin(); it!=emitted.rend(); ++it) out.push_back(*it);
  return out;
}

static std::vector<uint8_t> decode_tile(const std::vector<uint8_t>& coded,
                                        const std::array<uint16_t,256>& freq,
                                        uint32_t original) {
  if (coded.size()<4) throw std::runtime_error("truncated tile state");
  std::array<uint32_t,256> cum{}; std::array<uint8_t,TOTAL> symbol{}; uint32_t sum=0;
  for (size_t i=0;i<256;++i) { cum[i]=sum; for(uint32_t j=0;j<freq[i];++j) symbol[sum+j]=uint8_t(i); sum+=freq[i]; }
  uint32_t state=0; for(int i=0;i<4;++i) state |= uint32_t(coded[i]) << (8*i);
  size_t cursor=4; std::vector<uint8_t> out; out.reserve(original);
  for(uint32_t n=0;n<original;++n) {
    uint32_t slot=state & (TOTAL-1); uint8_t value=symbol[slot]; out.push_back(value);
    state = uint32_t(freq[value]) * (state >> SCALE_BITS) + slot - cum[value];
    while(state < RANS_L && cursor < coded.size()) state = (state << 8) | coded[cursor++];
  }
  return out;
}

static void encode(const std::string& input, const std::string& output) {
  std::ifstream in(input, std::ios::binary); std::ofstream out(output, std::ios::binary | std::ios::trunc);
  if(!in || !out) throw std::runtime_error("cannot open codec path"); out.write(MAGIC,8);
  std::vector<uint8_t> tile(TILE); uint64_t tiles=0, source=0;
  while(in) {
    in.read(reinterpret_cast<char*>(tile.data()), tile.size()); size_t size=size_t(in.gcount()); if(!size) break;
    tile.resize(size); auto freq=normalized(tile); auto coded=encode_tile(tile,freq);
    write_value<uint32_t>(out,uint32_t(size)); write_value<uint32_t>(out,uint32_t(coded.size()));
    out.write(reinterpret_cast<const char*>(freq.data()), sizeof(freq));
    out.write(reinterpret_cast<const char*>(coded.data()), coded.size());
    source += size; ++tiles; tile.resize(TILE);
  }
  std::cerr << "encoded " << source << " bytes in " << tiles << " tiles\n";
}

static void decode(const std::string& input, const std::string& output) {
  std::ifstream in(input,std::ios::binary); std::ofstream out(output,std::ios::binary|std::ios::trunc);
  char magic[8]; in.read(magic,8); if(!in || !std::equal(magic,magic+8,MAGIC)) throw std::runtime_error("bad rANS magic");
  uint64_t tiles=0, restored=0;
  while(in.peek()!=EOF) {
    uint32_t original=read_value<uint32_t>(in), size=read_value<uint32_t>(in);
    std::array<uint16_t,256> freq{}; in.read(reinterpret_cast<char*>(freq.data()),sizeof(freq));
    std::vector<uint8_t> coded(size); in.read(reinterpret_cast<char*>(coded.data()),size); if(!in) throw std::runtime_error("truncated tile");
    auto decoded=decode_tile(coded,freq,original); out.write(reinterpret_cast<const char*>(decoded.data()),decoded.size());
    restored += decoded.size(); ++tiles;
  }
  std::cerr << "decoded " << restored << " bytes in " << tiles << " tiles\n";
}

int main(int argc,char** argv) {
  try {
    if(argc!=4) throw std::runtime_error("usage: round29_tile_rans <encode|decode> <input> <output>");
    std::string mode=argv[1]; if(mode=="encode") encode(argv[2],argv[3]); else if(mode=="decode") decode(argv[2],argv[3]); else throw std::runtime_error("unknown mode");
  } catch(const std::exception& error) { std::cerr << "ERROR: " << error.what() << "\n"; return 1; }
  return 0;
}
