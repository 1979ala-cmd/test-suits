"""
Tests for DAG Runtime Service in AIONIQ Controller.
"""
import pytest
from unittest.mock import Mock, patch, AsyncMock


class TestDAGRuntime:
    """Test suite for DAG Runtime execution engine."""

    def test_dag_initialization(self):
        """Test DAG runtime initialization."""
        from app.services.dag_runtime import DAGRuntime

        steps = [
            {"name": "step1", "type": "REST", "config": {}, "depends_on": []},
            {"name": "step2", "type": "TRANSFORM", "config": {}, "depends_on": ["step1"]}
        ]

        runtime = DAGRuntime(steps)
        assert runtime.steps == steps
        assert len(runtime.step_graph) == 2

    def test_validate_dag_valid(self):
        """Test validation of valid DAG."""
        from app.services.dag_runtime import DAGRuntime

        steps = [
            {"name": "step1", "depends_on": []},
            {"name": "step2", "depends_on": ["step1"]},
            {"name": "step3", "depends_on": ["step2"]}
        ]

        runtime = DAGRuntime(steps)
        assert runtime.validate_dag() is True

    def test_validate_dag_circular_dependency(self):
        """Test detection of circular dependencies."""
        from app.services.dag_runtime import DAGRuntime

        steps = [
            {"name": "step1", "depends_on": ["step2"]},
            {"name": "step2", "depends_on": ["step1"]}
        ]

        runtime = DAGRuntime(steps)
        with pytest.raises(ValueError, match="circular"):
            runtime.validate_dag()

    def test_validate_dag_missing_dependency(self):
        """Test detection of missing dependencies."""
        from app.services.dag_runtime import DAGRuntime

        steps = [
            {"name": "step1", "depends_on": ["nonexistent"]}
        ]

        runtime = DAGRuntime(steps)
        with pytest.raises(ValueError, match="missing"):
            runtime.validate_dag()

    def test_get_execution_order_simple(self):
        """Test execution order for simple DAG."""
        from app.services.dag_runtime import DAGRuntime

        steps = [
            {"name": "A", "depends_on": []},
            {"name": "B", "depends_on": ["A"]},
            {"name": "C", "depends_on": ["B"]}
        ]

        runtime = DAGRuntime(steps)
        order = runtime.get_execution_order()

        assert order.index("A") < order.index("B")
        assert order.index("B") < order.index("C")

    def test_get_execution_order_parallel(self):
        """Test execution order with parallel steps."""
        from app.services.dag_runtime import DAGRuntime

        steps = [
            {"name": "root", "depends_on": []},
            {"name": "parallel1", "depends_on": ["root"]},
            {"name": "parallel2", "depends_on": ["root"]},
            {"name": "merge", "depends_on": ["parallel1", "parallel2"]}
        ]

        runtime = DAGRuntime(steps)
        order = runtime.get_execution_order()

        root_idx = order.index("root")
        p1_idx = order.index("parallel1")
        p2_idx = order.index("parallel2")
        merge_idx = order.index("merge")

        assert root_idx < p1_idx
        assert root_idx < p2_idx
        assert p1_idx < merge_idx
        assert p2_idx < merge_idx

    def test_identify_parallel_steps(self):
        """Test identification of parallel executable steps."""
        from app.services.dag_runtime import DAGRuntime

        steps = [
            {"name": "root", "depends_on": []},
            {"name": "parallel1", "depends_on": ["root"]},
            {"name": "parallel2", "depends_on": ["root"]},
            {"name": "parallel3", "depends_on": ["root"]}
        ]

        runtime = DAGRuntime(steps)
        levels = runtime.get_parallel_execution_levels()

        assert "root" in levels[0]
        assert all(step in levels[1] for step in ["parallel1", "parallel2", "parallel3"])

    @pytest.mark.asyncio
    async def test_execute_step_success(self):
        """Test successful step execution."""
        from app.services.dag_runtime import DAGRuntime

        steps = [{"name": "test_step", "type": "TRANSFORM", "config": {}, "depends_on": []}]
        runtime = DAGRuntime(steps)

        with patch('app.handlers.get_handler') as mock_get_handler:
            mock_handler = AsyncMock()
            mock_handler.execute.return_value = {"result": "success"}
            mock_get_handler.return_value = mock_handler

            result = await runtime.execute_step("test_step", {})
            assert result["result"] == "success"

    @pytest.mark.asyncio
    async def test_execute_step_with_retry(self):
        """Test step execution with retry logic."""
        from app.services.dag_runtime import DAGRuntime

        steps = [{
            "name": "retry_step",
            "type": "REST",
            "config": {},
            "depends_on": [],
            "retry_attempts": 3,
            "retry_delay": 1
        }]
        runtime = DAGRuntime(steps)

        with patch('app.handlers.get_handler') as mock_get_handler:
            mock_handler = AsyncMock()
            # Fail twice, succeed on third attempt
            mock_handler.execute.side_effect = [
                Exception("Attempt 1 failed"),
                Exception("Attempt 2 failed"),
                {"result": "success"}
            ]
            mock_get_handler.return_value = mock_handler

            result = await runtime.execute_step("retry_step", {})
            assert result["result"] == "success"
            assert mock_handler.execute.call_count == 3

    @pytest.mark.asyncio
    async def test_execute_step_timeout(self):
        """Test step execution with timeout."""
        from app.services.dag_runtime import DAGRuntime
        import asyncio

        steps = [{
            "name": "timeout_step",
            "type": "REST",
            "config": {},
            "depends_on": [],
            "timeout": 1
        }]
        runtime = DAGRuntime(steps)

        with patch('app.handlers.get_handler') as mock_get_handler:
            mock_handler = AsyncMock()
            async def slow_execute(*args, **kwargs):
                await asyncio.sleep(5)  # Longer than timeout
                return {"result": "too late"}

            mock_handler.execute = slow_execute
            mock_get_handler.return_value = mock_handler

            with pytest.raises(asyncio.TimeoutError):
                await runtime.execute_step("timeout_step", {})

    @pytest.mark.asyncio
    async def test_execute_dag_sequential(self):
        """Test full DAG execution in sequential mode."""
        from app.services.dag_runtime import DAGRuntime

        steps = [
            {"name": "step1", "type": "TRANSFORM", "config": {}, "depends_on": []},
            {"name": "step2", "type": "TRANSFORM", "config": {}, "depends_on": ["step1"]},
            {"name": "step3", "type": "TRANSFORM", "config": {}, "depends_on": ["step2"]}
        ]
        runtime = DAGRuntime(steps)

        with patch.object(runtime, 'execute_step') as mock_execute:
            mock_execute.side_effect = [
                {"output": "step1_result"},
                {"output": "step2_result"},
                {"output": "step3_result"}
            ]

            result = await runtime.execute({}, mode="sequential")
            assert result["status"] == "completed"
            assert len(result["step_results"]) == 3

    @pytest.mark.asyncio
    async def test_execute_dag_parallel(self):
        """Test full DAG execution in parallel mode."""
        from app.services.dag_runtime import DAGRuntime

        steps = [
            {"name": "root", "type": "TRANSFORM", "config": {}, "depends_on": []},
            {"name": "p1", "type": "TRANSFORM", "config": {}, "depends_on": ["root"]},
            {"name": "p2", "type": "TRANSFORM", "config": {}, "depends_on": ["root"]}
        ]
        runtime = DAGRuntime(steps)

        with patch.object(runtime, 'execute_step') as mock_execute:
            mock_execute.side_effect = [
                {"output": "root_result"},
                {"output": "p1_result"},
                {"output": "p2_result"}
            ]

            result = await runtime.execute({}, mode="parallel")
            assert result["status"] == "completed"

    @pytest.mark.asyncio
    async def test_execute_dag_with_context_passing(self):
        """Test context passing between steps."""
        from app.services.dag_runtime import DAGRuntime

        steps = [
            {"name": "producer", "type": "REST", "config": {}, "depends_on": []},
            {"name": "consumer", "type": "TRANSFORM", "config": {}, "depends_on": ["producer"]}
        ]
        runtime = DAGRuntime(steps)

        with patch.object(runtime, 'execute_step') as mock_execute:
            def execute_with_context(step_name, context):
                if step_name == "producer":
                    return {"data": "test_value"}
                elif step_name == "consumer":
                    assert context.get("producer") == {"data": "test_value"}
                    return {"processed": context["producer"]["data"]}

            mock_execute.side_effect = execute_with_context
            result = await runtime.execute({})

            assert result["status"] == "completed"

    def test_get_step_dependencies(self):
        """Test getting step dependencies."""
        from app.services.dag_runtime import DAGRuntime

        steps = [
            {"name": "A", "depends_on": []},
            {"name": "B", "depends_on": ["A"]},
            {"name": "C", "depends_on": ["A", "B"]}
        ]

        runtime = DAGRuntime(steps)
        deps_c = runtime.get_step_dependencies("C")

        assert "A" in deps_c
        assert "B" in deps_c

    def test_can_execute_step(self):
        """Test checking if step can be executed."""
        from app.services.dag_runtime import DAGRuntime

        steps = [
            {"name": "A", "depends_on": []},
            {"name": "B", "depends_on": ["A"]},
            {"name": "C", "depends_on": ["A", "B"]}
        ]

        runtime = DAGRuntime(steps)

        # A can be executed immediately
        assert runtime.can_execute_step("A", set())

        # B can be executed after A
        assert runtime.can_execute_step("B", {"A"})
        assert not runtime.can_execute_step("B", set())

        # C needs both A and B
        assert runtime.can_execute_step("C", {"A", "B"})
        assert not runtime.can_execute_step("C", {"A"})
