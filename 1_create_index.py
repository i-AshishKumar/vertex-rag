import os
from dotenv import load_dotenv
from google.cloud import aiplatform


def main():
    load_dotenv()

    project_id = os.environ["PROJECT_ID"]
    region = os.environ["REGION"]
    bucket_name = os.environ["GCS_BUCKET"]
    deployed_index_id = os.getenv("DEPLOYED_INDEX_ID", "rag_deployed_index")

    # Must match your embedding model dimensions (text-embedding-005 is typically 768).
    dimensions = 768

    display_name = "rag-pdf-index"

    # IMPORTANT: Provide a GCS directory for index contents (can be empty initially).
    # This matches the official Vector Search quickstart pattern. :contentReference[oaicite:2]{index=2}
    contents_delta_uri = f"gs://{bucket_name}/vectorsearch/contents_delta/"

    aiplatform.init(
        project=project_id,
        location=region,
        staging_bucket=f"gs://{bucket_name}",
    )

    print("Creating MatchingEngineIndex (Vector Search index)...")
    index = aiplatform.MatchingEngineIndex.create_tree_ah_index(
        display_name=display_name,
        contents_delta_uri=contents_delta_uri,
        dimensions=dimensions,
        approximate_neighbors_count=150,
        distance_measure_type="DOT_PRODUCT_DISTANCE",
        # If you want streaming upserts later, keep STREAM_UPDATE:
        index_update_method="STREAM_UPDATE",
        # (Optional but good to be explicit)
        leaf_node_embedding_count=1000,
        leaf_nodes_to_search_percent=10,
    )

    print("Creating MatchingEngineIndexEndpoint...")
    endpoint = aiplatform.MatchingEngineIndexEndpoint.create(
        display_name=f"{display_name}-endpoint",
        public_endpoint_enabled=True,
    )

    print("Deploying index to endpoint...")
    endpoint.deploy_index(index=index, deployed_index_id=deployed_index_id)

    print("\n✅ Created resources:")
    print(f"INDEX resource name: {index.resource_name}")
    print(f"ENDPOINT resource name: {endpoint.resource_name}")
    print(f"DEPLOYED_INDEX_ID: {deployed_index_id}")

    print("\nAdd these to your .env:")
    print(f'VECTOR_INDEX_ID="{index.resource_name}"')
    print(f'VECTOR_INDEX_ENDPOINT_ID="{endpoint.resource_name}"')
    print(f'DEPLOYED_INDEX_ID="{deployed_index_id}"')


if __name__ == "__main__":
    main()