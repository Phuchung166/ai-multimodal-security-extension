"""Keep the Deepfake and Phishing branch outputs separate for DOM-evidence fusion."""
from schemas.model import FusionBranch, PipelineStatus
from schemas.phishing import FusionResponse


class FusionEngine:
    """Orchestrate branch status only; relation fusion is handled by media_relation."""

    @staticmethod
    def _operational_status(deepfake: FusionBranch, phishing: FusionBranch) -> PipelineStatus:
        statuses = (deepfake.status, phishing.status)
        if PipelineStatus.PROCESSING in statuses:
            return PipelineStatus.PROCESSING
        if all(status == PipelineStatus.COMPLETED for status in statuses):
            return PipelineStatus.COMPLETED
        if any(status in (PipelineStatus.PARTIAL, PipelineStatus.COMPLETED) for status in statuses):
            return PipelineStatus.PARTIAL
        if all(status == PipelineStatus.NO_DATA for status in statuses):
            return PipelineStatus.NO_DATA
        if PipelineStatus.CANCELLED in statuses:
            return PipelineStatus.CANCELLED
        if PipelineStatus.MODEL_ERROR in statuses:
            return PipelineStatus.MODEL_ERROR
        if PipelineStatus.MOCK in statuses:
            return PipelineStatus.MOCK
        if PipelineStatus.MODEL_NOT_CONFIGURED in statuses:
            return PipelineStatus.MODEL_NOT_CONFIGURED
        if PipelineStatus.NO_DATA in statuses:
            return PipelineStatus.NO_DATA
        return PipelineStatus.MODEL_NOT_CONFIGURED

    @staticmethod
    def _recommendation(status: PipelineStatus) -> str:
        if status == PipelineStatus.COMPLETED:
            return ("Hai nhánh đã hoàn tất. Kết quả Deepfake và Phishing được giữ riêng; "
                    "mức liên hệ theo đồ thị DOM nằm trong multimodal_fusion.")
        if status == PipelineStatus.PARTIAL:
            return "Một nhánh chưa có kết quả hợp lệ; hãy xem trạng thái từng nhánh trước khi diễn giải đồ thị DOM."
        if status == PipelineStatus.PROCESSING:
            return "Các nhánh vẫn đang xử lý; chưa có kết quả quét hoàn chỉnh."
        if status == PipelineStatus.NO_DATA:
            return "Không có media hoặc dữ liệu trang phù hợp để phân tích."
        if status == PipelineStatus.CANCELLED:
            return "Lượt quét đã bị hủy trước khi hoàn tất."
        if status == PipelineStatus.MOCK:
            return "Đầu ra MOCK chỉ dùng kiểm tra tích hợp, không phải kết quả phát hiện."
        if status == PipelineStatus.MODEL_ERROR:
            return "Có lỗi ở một hoặc nhiều nhánh; không thể đưa ra kết luận tổng hợp."
        return "Một hoặc nhiều model chưa được cấu hình."

    def combine(self, deepfake: FusionBranch, phishing: FusionBranch) -> FusionResponse:
        status = self._operational_status(deepfake, phishing)
        branches = {"deepfake": deepfake.status.value, "phishing": phishing.status.value}
        return FusionResponse(
            success=status in (PipelineStatus.COMPLETED, PipelineStatus.PARTIAL),
            status=status,
            recommendation=self._recommendation(status),
            deepfake=deepfake.model_dump(mode="json"),
            phishing=phishing.model_dump(mode="json"),
            branches=branches,
        )


fusion_engine = FusionEngine()
