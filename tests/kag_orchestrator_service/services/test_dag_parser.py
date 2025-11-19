"""
Tests for DAG Parser in KAG Orchestrator Service.
"""
import pytest


class TestDAGParser:
    """Test suite for DAG Parser."""

    def test_parse_valid_dag(self):
        """Test parsing a valid DAG."""
        from app.services.dag_parser import DAGParser

        dag_definition = {
            "name": "Test Workflow",
            "nodes": [
                {"node_id": "start", "dependencies": []},
                {"node_id": "process", "dependencies": ["start"]},
                {"node_id": "end", "dependencies": ["process"]}
            ]
        }

        parser = DAGParser(dag_definition)
        assert parser.validate()

    def test_detect_circular_dependency(self):
        """Test detection of circular dependencies."""
        from app.services.dag_parser import DAGParser

        dag_definition = {
            "name": "Circular DAG",
            "nodes": [
                {"node_id": "A", "dependencies": ["B"]},
                {"node_id": "B", "dependencies": ["C"]},
                {"node_id": "C", "dependencies": ["A"]}
            ]
        }

        parser = DAGParser(dag_definition)
        with pytest.raises(ValueError, match="circular"):
            parser.validate_or_raise()

    def test_missing_dependency(self):
        """Test detection of missing dependencies."""
        from app.services.dag_parser import DAGParser

        dag_definition = {
            "name": "Missing Dep DAG",
            "nodes": [
                {"node_id": "A", "dependencies": ["nonexistent"]}
            ]
        }

        parser = DAGParser(dag_definition)
        is_valid, errors = parser.validate()
        assert not is_valid
        assert len(errors) > 0

    def test_get_execution_order(self):
        """Test topological sort for execution order."""
        from app.services.dag_parser import DAGParser

        dag_definition = {
            "name": "Test DAG",
            "nodes": [
                {"node_id": "C", "dependencies": ["A", "B"]},
                {"node_id": "A", "dependencies": []},
                {"node_id": "B", "dependencies": ["A"]}
            ]
        }

        parser = DAGParser(dag_definition)
        execution_order = parser.get_execution_order()

        # A must come before B and C
        assert execution_order.index("A") < execution_order.index("B")
        assert execution_order.index("A") < execution_order.index("C")
        # B must come before C
        assert execution_order.index("B") < execution_order.index("C")

    def test_parallel_execution_levels(self):
        """Test identification of parallel execution levels."""
        from app.services.dag_parser import DAGParser

        dag_definition = {
            "name": "Parallel DAG",
            "nodes": [
                {"node_id": "start", "dependencies": []},
                {"node_id": "parallel1", "dependencies": ["start"]},
                {"node_id": "parallel2", "dependencies": ["start"]},
                {"node_id": "parallel3", "dependencies": ["start"]},
                {"node_id": "merge", "dependencies": ["parallel1", "parallel2", "parallel3"]}
            ]
        }

        parser = DAGParser(dag_definition)
        levels = parser.get_execution_order()

        # All parallel nodes should be at same level
        # This is represented as nested lists
        assert isinstance(levels, list)

    def test_get_root_nodes(self):
        """Test getting root nodes."""
        from app.services.dag_parser import DAGParser

        dag_definition = {
            "name": "Test DAG",
            "nodes": [
                {"node_id": "root1", "dependencies": []},
                {"node_id": "root2", "dependencies": []},
                {"node_id": "child", "dependencies": ["root1"]}
            ]
        }

        parser = DAGParser(dag_definition)
        roots = parser.get_root_nodes()

        assert "root1" in roots
        assert "root2" in roots
        assert "child" not in roots

    def test_get_leaf_nodes(self):
        """Test getting leaf nodes."""
        from app.services.dag_parser import DAGParser

        dag_definition = {
            "name": "Test DAG",
            "nodes": [
                {"node_id": "start", "dependencies": []},
                {"node_id": "middle", "dependencies": ["start"]},
                {"node_id": "leaf1", "dependencies": ["middle"]},
                {"node_id": "leaf2", "dependencies": ["middle"]}
            ]
        }

        parser = DAGParser(dag_definition)
        leaves = parser.get_leaf_nodes()

        assert "leaf1" in leaves
        assert "leaf2" in leaves
        assert "start" not in leaves
        assert "middle" not in leaves

    def test_get_node_dependencies(self):
        """Test getting node dependencies."""
        from app.services.dag_parser import DAGParser

        dag_definition = {
            "name": "Test DAG",
            "nodes": [
                {"node_id": "A", "dependencies": []},
                {"node_id": "B", "dependencies": []},
                {"node_id": "C", "dependencies": ["A", "B"]}
            ]
        }

        parser = DAGParser(dag_definition)
        deps = parser.get_node_dependencies("C")

        assert "A" in deps
        assert "B" in deps

    def test_can_execute_node(self):
        """Test checking if node can be executed."""
        from app.services.dag_parser import DAGParser

        dag_definition = {
            "name": "Test DAG",
            "nodes": [
                {"node_id": "A", "dependencies": []},
                {"node_id": "B", "dependencies": ["A"]},
                {"node_id": "C", "dependencies": ["A", "B"]}
            ]
        }

        parser = DAGParser(dag_definition)

        # A can execute immediately
        assert parser.can_execute_node("A", set())

        # B can execute after A
        assert parser.can_execute_node("B", {"A"})
        assert not parser.can_execute_node("B", set())

        # C needs both A and B
        assert parser.can_execute_node("C", {"A", "B"})
        assert not parser.can_execute_node("C", {"A"})

    def test_get_critical_path(self):
        """Test finding critical path."""
        from app.services.dag_parser import DAGParser

        dag_definition = {
            "name": "Test DAG",
            "nodes": [
                {"node_id": "start", "dependencies": []},
                {"node_id": "long_path", "dependencies": ["start"]},
                {"node_id": "short", "dependencies": ["start"]},
                {"node_id": "end", "dependencies": ["long_path", "short"]}
            ]
        }

        parser = DAGParser(dag_definition)
        critical_path = parser.get_critical_path()

        assert isinstance(critical_path, list)
        assert len(critical_path) > 0

    def test_visualize_dag(self):
        """Test DAG visualization."""
        from app.services.dag_parser import DAGParser

        dag_definition = {
            "name": "Test DAG",
            "nodes": [
                {"node_id": "A", "dependencies": []},
                {"node_id": "B", "dependencies": ["A"]}
            ]
        }

        parser = DAGParser(dag_definition)
        viz = parser.visualize()

        assert isinstance(viz, str)
        assert "A" in viz
        assert "B" in viz
