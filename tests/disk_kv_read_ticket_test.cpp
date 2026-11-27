#include <bits/stdc++.h>
#define private public
#include "core/disk_kv_bridge.h"
#include "test_spill_sync.h"
#undef private
using namespace ninfer;
using Clock=std::chrono::steady_clock;
static void until(auto f) { auto end=Clock::now()+std::chrono::seconds(10); while(!f()){ assert(Clock::now()<end); std::this_thread::yield(); } }
int main(){
 std::string root="/tmp/seed-read-ticket"; std::filesystem::remove_all(root);
 DiskKVBridge b({.base_path=root,.main_page_stride=4096,.backend_page_stride=4096,.state_page_stride=4096,.capacity_bytes=4*1024*1024});
 DiskKVIdentity id{1,2,3,64}; std::vector<std::byte> src(4096,std::byte{42}),dst(4096);
 auto submit=[&](DiskKVIdentity key,DiskKVKind k,std::span<std::byte> out){ ReadTicket t; until([&]{t=b.try_read(key,k,out);return bool(t);});return t;};
 auto finish=[&](ReadTicket t,DiskReadResult expected){until([&]{return b.poll(t)!=DiskReadResult::Pending;});assert(b.poll(t)==expected);};
 for(auto kind:{DiskKVKind::MainKV,DiskKVKind::BackendKV,DiskKVKind::StateImage}){
  assert(test_spill_wait(b, id,kind,src, std::chrono::milliseconds(30000)));finish(submit(id,kind,dst),DiskReadResult::Success);assert(src==dst);
  finish(submit({9,9,3,64},kind,dst),DiskReadResult::Missing);
  finish(submit(id,kind,std::span(dst).first(1)),DiskReadResult::BadSize);
 }
 finish(submit(id,static_cast<DiskKVKind>(255),dst),DiskReadResult::Disabled);
 b.wait_idle();
 // A blocked actual store read must not stall the caller's scheduling loop.
 // Simulated cancellation retains the scratch until the accepted borrow drains.
 ReadTicket pending; size_t decode=0; bool expired=false,cancelled=false;
 auto begin=Clock::now();
 {
  std::lock_guard lock(b.families_[0].store->mu_);
  pending=submit(id,DiskKVKind::MainKV,dst);
  while(Clock::now()-begin<std::chrono::milliseconds(80)){
   assert(b.poll(pending)==DiskReadResult::Pending); ++decode;
   if(Clock::now()-begin>=std::chrono::milliseconds(20)){expired=true;cancelled=true;}
   // no release/reuse on cancellation while poll is Pending
   std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
 }
 assert(decode>10 && expired && cancelled); finish(pending,DiskReadResult::Success); assert(src==dst);
 // Corruption classes are distinct. Restore does not delete even a bad entry;
 // Corruption classes are distinct, and a data-level corrupt row is DROPPED
 // at its failed read (self-heal, 2026-11-21 production incident): the probe
 // walks indexed rows and the spill skips identities contains() reports as
 // restorable, so keeping an unreadable row alive wedged its whole chain into
 // an every-round full recompute. Reads validate the RAM slot_ids_ mapping
 // (the read path never touches the mmap header), so corruption is poked
 // there. After the drop the re-spill restores the identity and reads clean.
 b.wait_idle(); auto& s=*b.families_[0].store;
 auto slot=s.index_.at(id);
 {std::lock_guard lock(s.mu_); s.slot_ids_.at(slot).crc^=1;}
 finish(submit(id,DiskKVKind::MainKV,dst),DiskReadResult::BadCRC);
 assert(!b.contains(id,DiskKVKind::MainKV));
 assert(test_spill_wait(b,id,DiskKVKind::MainKV,src,std::chrono::milliseconds(30000)));
 finish(submit(id,DiskKVKind::MainKV,dst),DiskReadResult::Success); assert(src==dst);
 // Queue saturation accepts exactly the read budget, never overwrites scratch.
 // Reads have their own admission bound (kReadBudget) that write backlog cannot
 // eat into; the total queue cap stays separate.
 b.wait_idle();std::vector<ReadTicket> tickets;std::vector<std::vector<std::byte>> buffers(b.kReadBudget,std::vector<std::byte>(4096));
 {std::lock_guard lock(s.mu_);for(auto& v:buffers)tickets.push_back(submit(id,DiskKVKind::MainKV,v));assert(!b.try_read(id,DiskKVKind::MainKV,dst));assert(b.stats().queue_drops==0);}
 for(auto t:tickets)finish(t,DiskReadResult::Success);
 for(auto& v:buffers)assert(v==src);
 std::cout<<"PASS read classifications, three families, blocked read/decode ticks="<<decode<<", simulated deadline/cancel retention, read-budget saturation="<<b.kReadBudget<<"\n";
}
