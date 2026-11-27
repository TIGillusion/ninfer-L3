#include "runtime/engine/admission_policy.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::runtime {
namespace {

[[nodiscard]] bool contains(std::span<const std::uint64_t> ids, std::uint64_t id) noexcept {
    return std::find(ids.begin(), ids.end(), id) != ids.end();
}

[[nodiscard]] bool is_donor(const AdmissionProtection& protection, std::uint64_t id) noexcept {
    return contains(
        std::span<const std::uint64_t>(protection.donor_ids.data(), protection.donor_count), id);
}

void validate_committed_partition(const AdmissionProtection& protection,
                               std::span<const CommittedAdmissionSnapshot> committed) {
    if (committed.size() > kMaximumConcurrency) {
        throw std::invalid_argument("protected admission exceeds startup concurrency");
    }
    for (std::size_t row = 0; row < committed.size(); ++row) {
        const CommittedAdmissionSnapshot& request = committed[row];
        if (request.request_id == 0 || request.request_id == protection.head_request_id) {
            throw std::invalid_argument("protected admission contains an invalid request");
        }
        for (std::size_t prior = 0; prior < row; ++prior) {
            if (committed[prior].request_id == request.request_id) {
                throw std::invalid_argument("protected admission contains a duplicate request");
            }
        }
        if (is_donor(protection, request.request_id)) {
            if (request.backfill_epoch == protection.epoch_id &&
                request.backfill_class == BackfillClass::Persistent) {
                throw std::logic_error("frozen donor was relabelled as a persistent borrower");
            }
            continue;
        }
        if (request.backfill_epoch != protection.epoch_id ||
            request.backfill_class != BackfillClass::Persistent) {
            throw std::logic_error("new admission is outside protected-head ownership");
        }
    }
}

} // namespace

AdmissionProtection make_admission_protection(std::uint64_t epoch_id, std::uint64_t head_request_id,
                                              ProgramResourceRevision resource_revision,
                                              std::span<const CommittedAdmissionSnapshot> committed) {
    if (epoch_id == 0 || head_request_id == 0 || resource_revision.value == 0 || committed.empty() ||
        committed.size() > kMaximumConcurrency) {
        throw std::invalid_argument("invalid protected-admission identity");
    }
    AdmissionProtection protection{
        .epoch_id          = epoch_id,
        .head_request_id   = head_request_id,
        .resource_revision = resource_revision,
    };
    for (const CommittedAdmissionSnapshot& request : committed) {
        if (request.request_id == 0 || request.request_id == head_request_id ||
            contains(
                std::span<const std::uint64_t>(protection.donor_ids.data(), protection.donor_count),
                request.request_id)) {
            throw std::invalid_argument("invalid protected-admission incumbent");
        }
        protection.donor_ids[protection.donor_count++] = request.request_id;
    }
    return protection;
}

void rebind_admission_protection(AdmissionProtection& protection,
                                 std::span<const CommittedAdmissionSnapshot> committed,
                                 ProgramResourceRevision resource_revision) {
    if (protection.epoch_id == 0 || protection.head_request_id == 0 ||
        resource_revision.value == 0) {
        throw std::invalid_argument("invalid protected-admission rebind");
    }
    validate_committed_partition(protection, committed);
    protection.resource_revision = resource_revision;
}

bool protection_has_live_donor(const AdmissionProtection& protection,
                               std::span<const CommittedAdmissionSnapshot> committed) noexcept {
    return std::any_of(committed.begin(), committed.end(), [&](const CommittedAdmissionSnapshot& request) {
        return is_donor(protection, request.request_id);
    });
}

bool persistent_backfill_is_authorized(const AdmissionProtection& protection,
                                       std::uint64_t candidate_request_id,
                                       std::span<const CommittedAdmissionSnapshot> committed,
                                       ProgramResourceRevision program_proof_revision) noexcept {
    if (candidate_request_id == 0 || candidate_request_id == protection.head_request_id ||
        program_proof_revision.value == 0 ||
        program_proof_revision != protection.resource_revision ||
        !protection_has_live_donor(protection, committed)) {
        return false;
    }
    for (const CommittedAdmissionSnapshot& request : committed) {
        if (request.request_id == candidate_request_id) { return false; }
        if (!is_donor(protection, request.request_id) &&
            (request.backfill_epoch != protection.epoch_id ||
             request.backfill_class != BackfillClass::Persistent)) {
            return false;
        }
    }
    return true;
}

} // namespace ninfer::runtime
