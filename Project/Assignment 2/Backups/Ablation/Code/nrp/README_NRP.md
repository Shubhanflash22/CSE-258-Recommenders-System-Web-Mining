# Running on NRP (namespace shi-group-ece-advanced, volume fsr-data mounted at /work, folder /work/f1)

1. Stop everything and clean the volume (old jobs, old state, old code):
   kubectl delete job ab-cpu ab-gpu lat-cpu -n shi-group-ece-advanced
   kubectl apply -f nrp\loader-pod.yaml -n shi-group-ece-advanced
   kubectl exec ab-loader -n shi-group-ece-advanced -- sh -c "nohup rm -rf /work/f1/Ablation /work/f1/state /work/f1/state_latent /work/f1/results /work/f1/results_latent > /tmp/rm.log 2>&1 &"
   (the delete of ~10,000 small files takes a few minutes; check with:  kubectl exec ab-loader -n shi-group-ece-advanced -- ls /work/f1 )
2. Copy this folder onto the volume (run from the folder that CONTAINS Ablation):
   kubectl cp Ablation ab-loader:/work/f1/Ablation -n shi-group-ece-advanced
   kubectl delete pod ab-loader -n shi-group-ece-advanced
3. Start the study (one job, one pod):
   kubectl apply -f Ablation\nrp\all-in-one.yaml -n shi-group-ece-advanced
4. Look at it (all fast, they read small files only):
   kubectl top pods -n shi-group-ece-advanced                       # CPU should be about 10000m or more of 12000m
   kubectl exec <pod> -n shi-group-ece-advanced -- python status.py
   kubectl exec <pod> -n shi-group-ece-advanced -- cat /work/f1/results/leaderboard_mae.txt     (also leaderboard_exact.txt; refreshed every 30 min)
5. Copy the results home:  kubectl cp <pod>:/work/f1/results .\results_nrp -n shi-group-ece-advanced
6. When the search is finished (status.py shows no new best for many hours):  kubectl exec -it <pod> -- python unlock_test.py --yes   (once)
   Delete the job when done:  kubectl delete job ab-all -n shi-group-ece-advanced

NRP rules this respects: no idle/sleep jobs, CPU jobs off GPU nodes, requests = limits, CPU use 20-200% of the request, memory 20-150%.
The loader pod is the only sleeping pod: delete it as soon as the copy is done.
